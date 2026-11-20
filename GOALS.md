# Alexandria Audiobook — Quality Goals

What "good" means for this app, as numbers a script can check.

Every current value below is a measurement with a source you can re-run. Every
target is a commitment. Where there is no baseline yet, the goal is *to take
the measurement*, and it says so — an unmeasured target is a wish, and this
document does not contain wishes.

**Last updated:** 2026-10-20 (added source-review remediation goal 3.5; measurements retain their recorded dates)

## How to read this

Each goal starts with a plain-language box explaining what it is, why it
matters to someone listening to the finished audiobook, and why the target is
believed reachable. Then comes the technical detail: the **metric** (what is
counted), the **probe** (the script that counts it), the **current** value with
its evidence, and the **target**.

Three status markers:

- **MET** — measured at or beyond target. Keep a test so it stays there.
- **OPEN** — measured, below target. The gap is the work.
- **NO BASELINE** — not measured. The first task is the measurement, not the fix.

A target is only listed when something in the measured record suggests it is
reachable — a better arm, a cloud model, a human ceiling. Where the ceiling
itself is unknown, the goal says so rather than inventing a number.

> **Where things are.** Open goals come first, then `# Part II — Met`. The
> split is by status rather than topic, so what is left to do reads top-down
> without scrolling past what is finished. Goal numbers are unchanged — 2.7 is
> 2.7 in either part.

> **This note deliberately carries no line number.** It used to, and the number
> was correct — a test recomputed it and refused a stale one. It still cost a
> manual merge resolution on **every** pull request that added a paragraph
> above Part II, three times on 2026-09-04 alone, and each time BOTH sides of
> the conflict were wrong: two branches that each grew the open half by a
> different amount produce two different numbers, neither of them the number
> after merging. A derived value stored in a file that cannot take a merge
> driver — GOALS.md carries prose, so `merge=ours` would discard real edits —
> is a conflict generator, and the fix is to stop storing it. Run
> `python -m tests.test_goals_navigation` from `app/` to print where Part II
> currently starts.

### A few words that repeat

- **A book's "gold" set** — a few hundred lines from that book where a human
  wrote down who really speaks each one. It is the answer key. Everything is
  scored against it.
- **An "arm"** — one complete attempt at a task using one particular method, so
  two arms can be compared fairly. Like running the same race twice with
  different shoes.
- **"Held-out"** — material deliberately kept away from the system while it was
  being built, so testing on it shows real ability rather than memory.
- **The "ceiling"** — the best score anything could plausibly get, measured by
  having a human compete against herself. Scores mean little without it.

---



# Part I — Open

*Still being worked on: measured and short of target, partly met, or not yet measured at all.*

## 1. Speaker attribution — who says which line



The core task. Everything downstream inherits its errors: a misattributed line
gets the wrong voice, and no amount of TTS quality repairs it.

### 1.3 Generalisation beyond the four books

> **What this is.** Checking the app works on novels it has never encountered,
> rather than only the handful used while building it.
>
> **Why it matters.** A cook who can only make one dish is not a cook. If the
> app only performs well on the four books it was tuned against, it is not a
> product — it is a demo. Users will bring their own books.
>
> **Why this is reachable.** It is mostly a bookkeeping problem, not a
> capability problem. Public-domain novels with human-written answer keys
> already exist — 28 of them, freely available. The previous test was spoiled
> because 25 of those 28 had accidentally been used during development, which
> is like grading a student on questions they had already seen. When the truly
> unseen books were scored, the drop was **4.4 points** — real, but modest. The
> work is running a clean test, not building a new ability.

**Where this stands, as of 2026-09-30 (a summary of the dated updates below):** the target (a held-out
gap within 5 points) is met on three of the six bases measured on the 28-novel instrument: Qwen3.8-27B
UD-Q3_K_XL (-2.2), Qwen3.6-35B-A3B UD-IQ2_XXS (-3.3) and DeepSeek v4-pro (+1.8); it is missed on Qwen3-8B
Q4_K_M (-7.2), Qwen3.5-9B Q4_K_M (-8.7) and Qwen3.6-35B-A3B UD-IQ1_M (-5.2), so the goal stays open for those. The 2026-09-30 Qwen3-8B UD-Q2_K_XL fold-swap adapter (-3.27, same sign convention) is a seventh
row but not a like-for-like one: its "development" side is the nine books it trained on, not the 28-novel instrument (see the 2026-09-30 block). The first "Current" block below is
the 2026-08-08 base-arm measurement (-12.6, a different model and prompt), kept for history.

**Thunder confirmation completed 2026-09-30.** The frozen Qwen3-8B fold-swap
adapter, trained on nine PDNC books, scores 69.28% on 5,543 sampled quotations
from the other nineteen, versus 63.03% for base (+6.24 points; 895 fixes,
549 regressions). Its matching nine-book development score is 72.54% versus
61.77% base. The adapter's quote-weighted development-to-held-out gap is
**3.27 points** (-3.27 in the convention of the summary above), inside the
five-point criterion for this configuration. The development books are the
nine this adapter trained on, so this is a train-versus-held-out gap for one
frozen adapter and quant, not a 28-novel-instrument measurement like the rows
above. This completes the previously requested matching comparison; broader
model-specific generalisation remains OPEN. Book exclusion is verified (none
of the nineteen held-out books appears in the training windows). At that
point, author exclusion rested on a provisional manual title-to-author
comparison; the retrospective audit below supersedes that limitation.
Sixteen held-out books improve and three regress.

**Author separation, 2026-10-10.** A retrospective audit of canonical public
author metadata confirms author separation between the frozen adapter-training
and evaluation splits, with no missing or ambiguous mappings. This does not
establish exclusion from base-model pretraining or close the broader
generalisation goal.

CPU error analysis finds alias-aware gold-speaker coverage on all 5,543 IDs
in both fixture-augmented full rosters; this does not test production roster
discovery. LoRA leaves 1,590 answered wrong
rows and 113 unanswered; its 549 regressions comprise 494 answered wrong and
55 unanswered. These categories measure saved samples, not causes. They
support investigating selection and response handling before expanding
rosters for this run. Evidence: [fold-swap report](docs/results/thunder-a100-foldswap-2026-09-30.md),
[matching development report](docs/results/thunder-japanese-development-2026-09-30.md)
and [CPU error analysis](docs/results/thunder-cpu-followups-2026-09-30.md).

**Bounded diagnostic follow-up, 2026-10-10.** Measured on a local set that
is not in the repo; the inputs and detailed results remain private. Capture-only
work improves future diagnosis, but establishes neither a cause for the
historical unanswered rows nor an accuracy gain. The next step remains to
reproduce and classify failures on development data, then confirm any
intervention on fresh held-out material.

**Metric** — accuracy on held-out books never used in development.
**Probe** — PDNC gold sets (`attribution_gold_pdnc_*.json`, 1270 / 640 / 584
rows) plus `attribution_gold_random.json`.
**Current** — measured cleanly 2026-08-08 (`pdnc_generalisation.py`) on the
**base** arm, which has no PDNC training at all, so contamination does not
apply to it:

| group | books | rows | accuracy |
|---|---|---|---|
| never looked at by this project | 25 | 3000 | **71.0%** |
| the three quoted in 1.1 | 3 | 360 | **83.6%** |

**Gap −12.6 points against a target of 5. OPEN, and failing by more than
double.**

**Re-measured 2026-09-27 on all 28 PDNC novels, one segmenter — gap −7.2, still
OPEN.** Qwen3-8B Q4_K_M base (no adapter), `michel2_full`, reasoning low, 12
evenly spaced windows per book, every book's pass-1 segmentation regenerated by
today's code (`ab_test_runtime/pdnc_hard28/`), the attestation gate off for PDNC
as on every other cell (#676):

| group | books | rows | accuracy |
|---|---|---|---|
| the three quoted in 1.1 | 3 | 302 | **83.8%** |
| the other 25 | 25 | 2,215 | **76.6%** |

Gap **−7.2** (z = 2.8) against the target of 5. Artifact:
`lora_serving_eval__goal13-pdnc28-base-michel2_full-qwen3-8b-seg0926-attestoff-local9070xt-20260927.json`
(commit `c35ef342`). The gap is narrower than the −12.6 above, but that figure is a
different model and prompt, so this is a new baseline, not a measured improvement.
Per book it spans 51% (Winnie-the-Pooh) to 96% (Anne of Green Gables). The nine
books the adapter evaluations hold out score 78.5% against 76.9% for the other
nineteen — they are not a favourable subset, which makes every nine-novel adapter
number below more general than it looked.

**On Qwen3.8-27B the gap is inside the target — 2026-09-27: −2.2, MET for that
model, still OPEN for Qwen3-8B.** The same instrument (28 novels, `michel2_full`,
reasoning low, 12 windows per book, `pdnc_hard28` segmentation, attestation gate off,
base only) on Qwen3.8-27B UD-Q3_K_XL, local 9070 XT:

| group | books | rows | Qwen3-8B | Qwen3.8-27B |
|---|---|---|---|---|
| the three quoted in 1.1 | 3 | 302 | 83.8% | **95.7%** (289/302) |
| the other 25 | 25 | 2,215 | 76.6% | **93.5%** (2,070/2,215) |
| gap | | | −7.2 (z = 2.8) | **−2.2** (z = 1.5) |

Overall 93.7%, no unanswered rows; per book 76% (Hard Times) to 100% (The Man Who Was
Thursday). Artifact:
`lora_serving_eval__goal13-pdnc28-base-michel2_full-qwen38-27b-q3kxl-seg0926-attestoff-local9070xt-20260927.json`.
**"The three quoted in 1.1" are Pride and Prejudice, The Awakening and The Sign of the
Four** — named here because nothing else did: a rescore that guessed them from the
`goal13_development_*` file names produced a *positive* gap for Qwen3-8B, and only this
set reproduces the recorded 253/302. What the two models show is that the gap depends
on the model; two points cannot say whether it is the books or the model's strength.
One run, one quant, 12 windows per book.

**Six bases on the same instrument (2026-09-28): the gap is a model-strength effect, and it reverses at the top.**

| base | overall | three quoted in 1.1 | other 25 | gap |
|---|---:|---:|---:|---:|
| Qwen3-8B Q4_K_M | 77.4% | 83.8% | 76.6% | −7.2 (z = 2.8) |
| Qwen3.5-9B Q4_K_M | 77.4% | 85.1% | 76.4% | −8.7 (z = 3.4) |
| Qwen3.6-35B-A3B UD-IQ2_XXS | 87.5% | 90.4% | 87.1% | **−3.3** (z = 1.6) |
| Qwen3.6-35B-A3B UD-IQ1_M | 88.8% | 93.4% | 88.2% | −5.2 (z = 2.7) |
| Qwen3.8-27B UD-Q3_K_XL | 93.7% | 95.7% | 93.5% | **−2.2** (z = 1.5) |
| DeepSeek v4-pro (API, thinking off) | **97.3%** | 95.7% | **97.5%** | **+1.8** (z = −1.8) |

Measured: the gap correlates with overall accuracy at **r = 0.94 across the six**, and at the
top it **reverses** — DeepSeek scores the other 25 books slightly *higher* than the three
quoted in 1.1. Inference: the three are not intrinsically easier; they look easier only to
weaker models (plausibly because the prompt was developed on them), so 1.3's gap is a
model-strength effect and a strong enough model generalises without it. On this reading the
target is met by every base at or above ~87% (A3B IQ2_XXS, Qwen3.8, DeepSeek) and missed by
the 8–9B ones; whether 1.3 is closed depends on which model it is about — an owner decision.
DeepSeek ran with thinking **off** (on the four-book set off vs low measured 94.9 vs 95.4, at a
tenth of the time); every local base ran reasoning low. Qwen3.5-9B left 63 rows unanswered
(counted wrong). A3B UD-IQ3_XXS was refused by the GPU guard on the night (its own server held
the card) and is re-queued. The DeepSeek run cost $0.71. Artifacts:
`lora_serving_eval__goal13-pdnc28-base-michel2_full-{qwen35-9b-q4km,qwen36-35b-a3b-iq2xxs,qwen36-35b-a3b-iq1m}-seg0926-attestoff-local9070xt-20260927.json`,
`lora_serving_eval__goal13-pdnc28-base-michel2_full-deepseek-v4-pro-thinking-off-seg0926-attestoff-api-20260928.json`.

**Trained adapters on never-trained books — the confirmation the Priority list
asks for (2026-09-26/27).** The `window25` adapters were trained on the 19 PDNC
novels *outside* the nine-book evaluation set, so all nine are held out for them
(paired base → adapter, 2,655 rows):

| adapter | rung | base → adapter | p |
|---|---|---|---|
| Qwen3-8B window25 | Q4_K_M | 75.5 → **82.8** (+7.3) | 2e−15 |
| A3B window25 | IQ1_M | 90.7 → **92.1** (+1.5) | 0.013 |
| A3B window25 | IQ3_XXS | 92.5 → 92.8 (+0.4) | 0.50 |
| Muse window25b | Q3_K_XL | 93.9 → 93.8 (−0.1) | 0.94 |

and the older 20-novel Qwen3.8 adapter gains +0.6 to +2.4 on its eight held-out
novels at Q4_K_M / Q3_K_XL. Training transfers to unseen books wherever the base
has room to improve. What no adapter has yet is a held-out number on the *other*
nineteen: every adapter trained so far holds out the same nine. A fold-swapped
adapter (trained on the nine, scored on the nineteen) would close that.

**The prompt gain holds on novels this project never tuned on (2026-09-17).**
Every prompt decision in 1.2 was made on the four light novels. DeepSeek
v4-pro (thinking off), shipped prompt against `michel2_full`, on two PDNC
novels scored against the published `quotation_info.csv` with the corpus cast
as the roster (`pdnc_fixture.py`): *Emma* 998 rows **96.9 → 99.4**, *The Sun
Also Rises* 1,759 rows **87.0 → 92.1**. The gain replicates on both and is
largest on the harder book, the same shape as on the light novels. This does
not move the current value above, which is a local-model figure; it says the
prompt result is not a four-book artefact. The nine-book PDNC matrix for the
local bases (A3B IQ3_XXS / IQ2_XXS / IQ1_M, Qwen3.5-9B, Qwen3-8B × the
prompt family, ~2,300 evenly spaced rows) is running on the RX 9070 XT and
will supply the local number; its first cell (A3B IQ3_XXS, michel2_full) sits
is final: **2,432/2,655 = 91.6%**, 0 blank — Emma 97.8, Northanger Abbey
97.3, Sense and Sensibility 96.0, Persuasion 94.5, The Awakening 93.4, Pride
and Prejudice 93.2, Mansfield Park 89.3, The Sign of the Four 82.0, The Sun
Also Rises 81.2 — on a 13 GB file with its experts in system RAM; its
`default` control on the same rows reads 73.9 over its first 1,200 rows
(the cell was interrupted and resumes). That is the local held-out number
this goal wanted: a nine-novel, 2,655-row fixture this project never tuned
on, above the four development books' 88.0 for the same model. Evidence —
`lora_serving_eval__a3b-iq3xxs-michel2_full-local-9070xt-pdnc9lite-low-schema-20260917.json`,
`lora_serving_eval__deepseek-v4-pro-api-pdnc_{emma,thesunalsorises}-batch25-thinking-off-{default,michel2_full}-20260917.json`.

**Author-held-out LoRA result, 2026-08-24.** Three adapters were trained on
twenty balanced PDNC novels while excluding every Austen, Chopin and Doyle
novel. They were then evaluated on all **2,494** labelled quotations from
*Pride and Prejudice* (1,270), *The Awakening* (584) and *The Sign of the
Four* (640). These are clean author-held-out books for these adapters:

| arm | correct / rows | accuracy | gain over same-run base |
|---|---:|---:|---:|
| base | 1911 / 2494 | **76.6%** | — |
| `adapter_author_heldout_balanced` | 2221 / 2494 | **89.1%** | **+12.4 points** |
| `adapter_speaker_longcontext_tophalf_5epoch` | 2173 / 2494 | **87.1%** | **+10.5 points** |
| `adapter_speaker_hardcases_split_nonmajor` | 2035 / 2494 | **81.6%** | **+5.0 points** |

The artifacts are `pdnc_new_adapter_*_full_b5.json`. Structured-output
windows that exhausted all passes were counted as failures rather than
silently omitted, so these are end-to-end harness results. On the separate
385-line local_series_0103 hard subset, the same arms scored **63.6% base, 78.4%
balanced, 77.9% long-context and 72.5% hard-cases**. This is measured evidence
of cross-author transfer and, on local_series_0103, cross-corpus transfer.

This result materially advances 1.3 but does **not** close it. The twenty PDNC
training novels are no longer held out for these adapters and cannot be used
as confirmatory evidence. The three excluded-author books supply the clean
three-book number required by the target, but they are also the favourable
top-third books identified below; they do not resolve the broad 25-book gap.
A broader confirmation must use books that were never in these adapters'
training data and must compare the same adapter on both development and
held-out sets. **That confirmation is now runnable, 2026-08-30.**
`attribution_gold_pdnc_{emma,mansfieldpark,northangerabbey,persuasion,senseandsensibility}.json`
supply **5,149 quotations across five Austen novels**, none of which appear in
the balanced adapter's twenty-novel training manifest (author `AUST` was
excluded wholesale). They are still one author, so they widen the held-out set
without widening its register — a five-book Austen result would confirm
transfer beyond the training novels, not transfer beyond Austen.

**CONFIRMED, 2026-08-31: the adapter transfers, and does BETTER on books it
never trained on.** The balanced adapter was run over all five never-trained
Austen novels and three of its own training books, 10,114 quotations, two arms,
one model load:

| half | rows | base | lora | delta |
|---|---:|---:|---:|---:|
| **held-out** (never trained) | 5,149 | 73.4% | **82.8%** | **+9.4** |
| **development** (in training) | 4,965 | 66.6% | 75.9% | +9.3 |

Per book, held-out: Emma 73.4→82.9 (+9.5), MansfieldPark 72.6→76.5 (+3.9),
NorthangerAbbey 68.2→91.4 (+23.3), Persuasion 71.9→75.6 (+3.7),
SenseAndSensibility 79.2→85.9 (+6.7). Artifacts are
`pdnc_eval__goal13_heldout_*.json` and `pdnc_eval__goal13_development_*.json`.

**DEV MINUS HELD-OUT is −6.9 points**, and the sign is the finding. A large
POSITIVE gap would be memorisation — the adapter doing well only where it had
seen the answers. It is negative: the adapter scores *higher* on the five books
it never saw than on its own twenty training novels. The gain itself is almost
identical on both halves, **+9.4 against +9.3**, which is what transfer looks
like and is not what memorisation looks like.

**What this still does not settle.** All five held-out books are Austen, so
this confirms transfer beyond the TRAINING NOVELS and not beyond the register;
a sixth author remains untested. The development half is three books and its
base rate is 6.8 points lower than the held-out half's, so the two halves are
not matched in difficulty and only the deltas should be compared across them.
Unanswered rows are absent here — 0.0% on all five held-out books — so
unlike the qwen3.5/3.8 evaluations these numbers are not confounded by the
unanswered-row mechanism recorded above. The older `adapter_mixed` also scores **2240/2494 (89.8%)** on
these three books, 0.7 points above the new balanced adapter, so the balanced
adapter is the strongest of the three new arms, not yet the unqualified
production winner.

**The gain does not carry to newer or larger models — 2026-08-30.** All three
adapters were evaluated on corrected gold (383 rows per arm) against three
models they were not trained for. Eight of the nine runs are usable:

| model | adapter | base | tuned | delta |
|---|---|---:|---:|---:|
| qwen35-27b-nf4 | `speaker_longcontext_tophalf_5epoch` | 72.6% | 75.5% | **+2.9** |
| qwen35-27b-nf4 | `speaker_hardcases_split_nonmajor` | 72.6% | 72.8% | +0.3 |
| qwen35-27b-nf4 | `author_heldout_balanced` | 72.6% | 71.5% | −1.0 |
| qwen35-35b-a3b-bf16 | `author_heldout_balanced` | 64.8% | 69.2% | **+4.4** |
| qwen35-35b-a3b-bf16 | `speaker_hardcases_split_nonmajor` | 64.8% | 68.1% | **+3.4** |
| qwen38-27b | `speaker_longcontext_tophalf_5epoch` | 71.0% | 70.8% | −0.3 |
| qwen38-27b | `speaker_hardcases_split_nonmajor` | 71.0% | 68.7% | −2.3 |
| qwen38-27b | `author_heldout_balanced` | 71.0% | 66.1% | −5.0 |

**Three of eight are positive and the best is +4.4**, against the +12.4 the
same balanced adapter gave on the 14B it was distilled for. On qwen38-27b every
arm is negative. Adapter gain is therefore a property of the adapter AND the
base model together, not of the adapter alone, and no figure in this section
should be quoted as applying to a model other than the one it was measured on.

The artifacts are `distill_eval__qwen3*-corrected-gold-*.json`. A ninth run,
`qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch`, reads 25.6% and is
**not a result**: its tuned arm returned an empty prediction on 266 of 383 rows
against 3–10% for every sibling, so it measures a generation failure. The
generation failure is recorded beside the artifact in
`distill_eval__qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch-corrected-gold-a100-loaderfix-20260828.INVALID.json`
and as a caveat in the results index, which is where a reader meets the
number. That model/adapter pair has no measurement until it is re-run.

Base accuracy differs by model (64.8–72.6%), so the deltas are comparable to
each other but the tuned columns are not comparable across rows.

**What all 38 adapter evaluations say together — 2026-09-03.** Every arm here
is normally read alone. Counted at once by
`app/experiments/adapter_outcome_survey.py` over every paired evaluation with
at least 50 rows per arm:

| model | n | median Δacc | median Δempty | helped |
|---|---|---|---|---|
| qwen3-14b | 15 | **+9.8** | +0.1 | **15/15** |
| qwen3.5 | 11 | +1.6 | +0.5 | 9/11 |
| qwen3.8 | 15 | **−0.3** | +1.8 | 5/15 |

*Refreshed 2026-09-03 after the rank-confirmation and thinking-off-full
artifacts landed; the survey is a re-read of whatever artifacts exist, so these
move as arms complete. Re-run it rather than quoting this table from memory.*

**Qwen3.8 has no reliable effect, with a long negative tail.** Median −0.3
with 5 of 15 arms helping is a coin flip in the middle — but the median hides
the spread, and the spread is where the failure lives. The thinking-off arm at
full n, run 2026-09-03 on 383 rows, is **−14.1 points with the tuned arm empty
on 26.4% of rows against the base's 3.4%**
(`distill_eval__qwen38-multientry-thinking-off-full-a100-20260901.json`). That
is the clearest, best-powered instance of the failure this project has been
chasing, and an earlier version of this paragraph — written before that
artifact was pulled — called the family "a coin flip" full stop. Both are true:
typical arms do nothing, and the bad ones are very bad.

**Emptiness is a symptom, not the tax.** "Adapters induce unanswered rows" is
stated repeatedly in this file. Across all 38 arms, 27 tuned arms have MORE
empty rows and **11 have fewer**, median +1.3 pp — so it is not a universal
cost of adapting. It does track failure: arms that helped moved +0.5 pp, arms
that hurt +3.4 pp. Emptiness accompanies a failed adaptation; it has not been
shown to cause one.

**The 14B result is unanimous, and rank confirmation is COMPLETE — 2026-09-04.**
15 of 15 arms helped. The shipped r16 holds its sign on both new books
(local_series_0016 **+8.3**, local_series_053 **+2.5**, against local_tag_04's +9.1), and
all four confirmation arms are now in:

| book | r16 | r32 | r32 − r16 |
|---|---|---|---|
| local_tag_04 (ladder) | +9.1 | +14.8 | **+5.7** |
| local_series_0016 | +8.3 | +6.0 | **−2.3** |
| local_series_053 | +3.7 | **+13.0** | **+9.3** |

**r32 wins on two books of three, mean +4.2 — but the spread is −2.3 to +9.3,
wider than the effect.** So r32 is probably the better default and is NOT the
clean win the single-book ladder implied. Book-level variance dominates the
configuration choice, which is the same conclusion the wire-format test
reached by a different route.

Two things this run corrects. The ladder's **+14.8 was a single-book number**
and reads as +6.0 and +12.3 elsewhere. And on 2026-09-04, after seeing only
the local_series_0016 arm (−2.3), this file was nearly amended to say the rank finding
was noise and r16 should stand; the very next arm was the largest r32 win in
the set. **Do not conclude from a partial confirmation run.**

Empty rows fell in three of the four arms (10→7, 23→6, 23→3) and rose in one
(10→13) — further evidence against reading emptiness as a cost of adapting.

**Gold correction, 2026-09-07.** `TSUKIHI` and `TSUKIHI ARARAGI` name the
same character, but the fixture omitted that alias pair while the roster showed
only the full name. `tsukihi_alias_rescore.json` non-destructively re-scores
every tracked artifact against the corrected fixture: 100 artifacts and 899
row-evaluations change. Historical JSON remains immutable, so figures involving
local_series_05 must use that ledger rather than their stored `correct` field.
The rank numbers above include the correction; it narrows r32's advantage over
r16 by 0.6 points and does not change the ordering.

**Where the compute has gone is the opposite of what this says.** Days went to
diagnosing the family with no reliable effect, while the family with a perfect
record was measured on one book.

**"Refusal" is a misnomer — corrected 2026-09-02.** Everything below called
this a refusal for three days. The raw outputs say otherwise. Of **93**
unanswered rows across the qwen38 artifacts that carry a `raw_response`,
**zero** are safety refusals: **81** are the model emitting its own
deliberation where the JSON belongs — *"We need answer user's request: assign
speaker names to entries, output ONLY valid JSON array, no markdown"* — **10**
are a literal `[]`, and **2** are malformed JSON. Twelve rows matched a
refusal regex; all twelve were the model **quoting the novel** (*"…I cannot
call it ideal,"*). Nothing declines. The model knows the task and the required
format and writes the reasoning instead of the answer, which is a
thinking-control failure, not an alignment one. The measured quantity is an
**unanswered** row — the word the evaluators already print. Historical artifact
tags keep `refusal` in their names because renaming them would orphan the
evidence they hold; the mechanism claim is what was wrong, not the data.

**Why qwen38 is worst: the adapters leave rows unanswered, and the unanswered
rows are the hard ones.** Every tuned arm answers fewer rows than its base — 13
to 37 empty predictions against 11 to 20 — and qwen38 answers fewest. Scored on ANSWERED
rows only, every arm turns positive or neutral (qwen38 goes −5.0 → −0.4,
−2.3 → +2.1, −0.3 → +1.1), which invites the reading that the adapter knows
the answer and merely declines to give it.

**That reading is wrong, and the check that kills it is worth keeping.**
Conditioning on "answered" conditions on an outcome. Scoring the BASE arm
separately on the rows the tuned arm refused versus the rows it answered:

| | base accuracy on rows tuned REFUSED | on rows tuned ANSWERED |
|---|---:|---:|
| across all nine runs | **11.4–61.5%** | **65.0–77.0%** |

The unanswered rows land squarely on the hard rows. So the answered-only figures are
selection-inflated in every run, and the all-rows numbers in the table above
are the honest ones: an unanswered row is a wrong answer, and in production it is
worse than a guess. **Do not quote answered-only deltas from these artifacts.**

What is genuinely new is the mechanism rather than a rescue: these adapters
change output COMPLIANCE, not only attribution, and the newer the base model
the more they suppress. That is a different failure from attributing badly and
suggests a different fix, but it does not soften the result above.

**What these nine artifacts do and do not verify about themselves — audited
2026-08-30.** The comparisons are sound. Base and tuned see byte-identical
prompts in all nine (383 of 383, none differing), the three runs sharing a base
produce identical base predictions, confirming determinism at temperature 0,
and no candidate set is oracle-derived, so the closed-oracle caveat does not
apply. The deltas above can be read as comparisons.

Two limits are recorded here because neither is visible from the artifacts:

- **The stamped gold covers a third of the rows.** Every run records
  `gold_path: app/fixtures/attribution_gold_local_tag_04.json` and that hash is
  correct, but the rows span three books — local_series_053 (162), local_series_0016
  (133), local_tag_04 (88). The recorded hash therefore verifies **88 of 383 rows**.
  A change to the other two books' gold would leave no trace. This is the same
  class of defect as the hardcoded evaluator note and is NOT covered by the
  fix for it.
- **Fourteen of 397 gold entries were not scored, and only ten are
  explained.** All ten `UNNAMED` entries are excluded, which is principled -
  they are unanswerable. The other four (`local_tag_04-00380`, `-00513`, `-00863`,
  `-01150`) are ordinary named speakers with ordinary lines, dropped for no
  reason recorded anywhere; `judged_by` does not distinguish them, since all
  397 entries carry the same value. At 1% this cannot move the result, but an
  unexplained filter is where a real bias would hide, so it is written down
  rather than rounded away.

**The unanswered rate replicates, and constrained decoding does not fix it —
2026-08-30.** A fresh A100 run of `author_heldout_balanced` on qwen3.8-27b
reproduces the pattern exactly: base **72.1%** with 3.9% of rows unanswered,
tuned **65.5%** with **11.7%** unanswered
(`lora_serving_eval__qwen38-fp8-author-balanced-q4km-scale01-compliance-a100-20260830.json`).
The adapter costs 6.6 points and triples the unanswered rate on a run that was
not part of the batch the mechanism was found in.

**GBNF-constrained decoding was tested and is not the repair.** A 2x2 on
local_series_0016 — {open, oracle} x {free, grammar}, n=139
(`grammar_constraint__local_series_0016__qwen__qwen3.8-27b__qwen38-fp8-author-balanced-grammar-a100-20260830.json`):

| | free | grammar |
|---|---:|---:|
| open, all rows | 61.2% | 59.0% |
| open, answerable only | **69.5%** | **69.5%** |
| oracle | 77.0% | 79.1% |

On the rows where the gold is actually in the roster the two are **identical —
82 of 118 both** — so constraining the output changed nothing that could be
changed. The open-condition difference is an artefact: 21 of 139 rows have gold
OUTSIDE the candidate list, and free decoding occasionally names it anyway
while the grammar forbids it. The oracle gain is +3 rows of 139 and is not
worth a claim on its own.

**This experiment does not test the unanswered rows**, and should not be read
as having done so: **zero rows were unanswered in all four arms.** Its own note
says it targets off-list errors. What repairs them is still unknown.

**One hypothesis is already dead.** The light-novel teacher corpus routes
12.8% of its rows to an `UNKNOWN` target, which looked like a candidate
mechanism — an adapter taught to answer `UNKNOWN` might decline when handed a
roster. It cannot be the explanation here: the three adapters trained on
`train__pdnc_*.jsonl`, which contains **0 `UNKNOWN` rows in 5,000**. The
corpus that carries them was built on 2026-08-30, after these adapters, for
future distillation.

The obvious follow-up — stratifying unanswered rows by whether the gold speaker was
in the evaluation roster, which would separate a roster defect from learned
blanking — **cannot be run on the existing artifacts**: `candidates` is empty
and `in_candidates` is `None` on every row of every serving evaluation. That
needs a re-run of the evaluator populating those fields, not a re-analysis.

**One of those three books had a dirty roster, 2026-08-30.** PDNC lists
`_group` and `_unknowable` as pseudo-characters in `character_info.csv`, and
`pdnc_fixture.py` copied them into the roster. *TheAwakening* carried both;
*Pride and Prejudice* and *The Sign of the Four* do not have them in the
source at all. So the 89.1% above was measured with the model offered two junk
candidates on one book of three and not on the other two — a difference in the
task, not in the adapter. The gold answers were unaffected (no row in those
three books asks for a pseudo-name), so **the accuracies stand as computed**;
what is compromised is their comparability across books. Fixed in the builder
and re-fixtured; the five held-out Austen novels below were built with the fix.

**Three interventions were piloted against that gap on 2026-08-18 and none
earned its confirmatory run.** Each is a five-book English PDNC pilot at 120
lines per book, pre-declared to open a sealed twenty-book set only on passing
a gate:

| pilot | artifact | baseline → arm |
|---|---|---|
| evidence spans | `pdnc_evidence__pilot__local-llamacpp.json` | 58.5% → 59.5% |
| sequence-aware | `pdnc_sequence__pilot__local-llamacpp.json` | 57.7% → 60.0% |
| targeted sequence | `pdnc_targeted_sequence__pilot__local-llamacpp.json` | 73.5% / 74.5% / 74.8% |

All three gates held and **the confirmatory sets remain sealed**. Six correct
lines in 600 is what separates the evidence arm from its baseline; the
targeted arms span eight. These are reasons not to spend the confirmatory run,
not results about attribution — and the sealed set stays sealed precisely so
that a later intervention can still be tested on books nothing has seen.

**Scored as PAIRED comparisons 2026-08-19** — the rows are the same lines in
both arms, so the headline percentages above understate how little separates
them. Discordant pairs and a two-sided exact McNemar:

| pilot | arm-only wins | baseline-only wins | p |
|---|---|---|---|
| evidence spans | 31 | 25 | 0.50 |
| sequence-aware | 30 | 16 | **0.054** |
| context evidence | 30 | 25 | 0.59 |

And the noise floor, which is the number that decides how to read them: the
`evidence` and `sequence` runs each measured **the identical baseline
condition**, hours apart, and disagreed on **33 of 600 rows (5.5%)**. That
churn is the same size as the discordant counts the interventions are being
judged on — 56, 46 and 55 pairs. (`sequence` and `context_evidence` disagreed
on 0 rows, so those two baselines are one measurement reused, not two.)

Sequence-aware at p=0.054 is the only one worth another look, and the right
next step is a repeat rather than a confirmatory run: one arm at p≈0.05 with a
5.5% run-to-run floor is exactly the shape a lucky draw takes.

**IT WAS A LUCKY DRAW. Repeated 2026-08-20** on the same five pilot books
(`pdnc_sequence__pilot__repeat2.json`), the sequence-aware arm **reversed**:

| run | baseline | arm | discordant | p |
|---|---|---|---|---|
| first | 57.7% | 60.0% | 30 / 16 | 0.054 |
| **repeat** | 59.8% | **58.7%** | 28 / 35 | **0.45** |

The two runs of the identical BASELINE condition disagreed on **61 of 600 rows
(10.2%)** — a noise floor even larger than the 5.5% measured the day before,
and larger than the effect either run claimed to see. Sequence-aware
resolution is not supported, the sealed twenty-book set stays sealed, and the
cost of finding this out was one repeat instead of a confirmatory run.

That is three interventions piloted against this gap and three that did not
earn their confirmatory run. The gap is still −12.6 points and nothing tested
so far has moved it.

**The three books this project quotes are not typical books.** Ranked against
all 28: The Sign of the Four **#2**, The Awakening **#8**, Pride and Prejudice
**#9** — every one in the top third. Per-book accuracy runs from 50.0%
(Mansfield Park, The Gambler) to 91.7%, median 73.3%, IQR 62.3–80.6. The PDNC
figures cited in 1.1 are real measurements of favourably-placed books, and
generalise 12.6 points worse than they appear.

**Quote type does not explain it.** PDNC labels each quote Explicit, Implicit
or Anaphoric, and the obvious hypothesis is that hard books carry more implicit
attribution. They do not: books at ≥50% implicit quotes median **73.3%**, books
below 50% median **73.3%** — identical. Whatever drives a 41-point spread
between novels, it is not the quote-type mix.

**Failure telemetry, 2026-08-15.** Joining the saved base predictions to the
candidate rosters and context windows for the five weakest books explains all
272 errors (`pdnc_failure_telemetry.py`). Gold candidate recall is **100%**:
no error is caused by a missing gold speaker. The dominant class is choosing a
different valid candidate (**149, 54.8%**), followed by missing a gold alias
explicitly present in the supplied context (**59, 21.7%**), invalid/out-of-
roster answers (**39, 14.3%**), and one 25-row block with no saved predictions
(**9.2%**). Candidate expansion is therefore the wrong intervention. The next
attribution work should improve selection/context use and keep batch-failure
recovery measurable; constrained output alone can address at most the smaller
invalid-answer class.

**First-person narrator intervention, 2026-08-15.** A clean same-run controlled
comparison on 120 quotations from each of three first-person books found a
specific, correctable selection failure (`pdnc_narrator_prior__clean-3book.json`).
Supplying the narrator's exact character identity raised *The Gambler* from
**60/120 (50.0%) to 93/120 (77.5%)**, *The Sun Also Rises* from **65/120
(54.2%) to 91/120 (75.8%)**, and the stronger *Mysterious Affair at Styles*
control from **97/120 (80.8%) to 102/120 (85.0%)**. The combined result is
**222/360 (61.7%) to 286/360 (79.4%)**, within 4.2 points of the 83.6%
development figure. Paired changes were +40/−7, +29/−3, and +6/−1; the first
two are decisive (p=1.1e-6 and 2.6e-6), while the smaller control gain is not
significant (p=0.125).

The generic control, which told the model to infer a first-person narrator but
did not supply the name, was neutral on *The Gambler* and slightly worse on
*The Sun Also Rises* (`pdnc_narrator_prior__local-llamacpp-generic.json`). The
gain therefore comes from the explicit book-level identity, not generic prompt
wording. The clean three-book run validates the optional narrator hint now
implemented in PR #299 and meets this intervention's stated evidence target.
It does **not** erase the broader 28-book generalisation gap: narrator metadata
must be known and supplied, and not every weak book is first-person.

**Generic context-evidence intervention rejected, 2026-08-16.** The gated
five-book pilot (`pdnc_context_evidence__pilot__local-llamacpp.json`) moved
accuracy only from **346/600 (57.7%) to 351/600 (58.5%)**: +0.83 percentage
points, with 30 corrected rows and 25 regressions (paired p=0.590). That misses
both advance gates (+3 points and p<0.05), so the planned 20-book confirmatory
run was correctly not started. The 55 correctness-changing rows do not support
a safe subset rule: gains/losses were 14/13 when the gold speaker was explicitly
mentioned and 16/12 when absent, while the largest book effects went in opposite
directions (*The Sun Also Rises* +13, *Persuasion* -12). The intervention mostly
shifts dialogue-turn alignment rather than reliably following evidence. Keep the
verified exact narrator metadata path; do not ship the generic prompt.

**Character-style selection intervention rejected, 2026-08-23.** The first
selection-side pilot reused the same 600 open-book qwen3-14b baseline rows and
seeded character profiles only from its predictions on explicitly attributed
quotes (`pdnc_character_style_selector__pilot.json`). A character 3–5-gram
TF-IDF profile replaced only generic/unknown final answers with a fixed 0.05
similarity-margin gate. It overrode 8 rows, gained 1 and lost 1: **346/600 to
346/600, +0.0 points, p=1.0**. It misses the predeclared +3-point/p<0.05 gate,
so no sealed book was opened. Persistent style alone does not repair the
selection gap in this form.

**Published LUAR representation-only intervention also rejected, 2026-08-23.**
The official EMNLP 2024 `gasmichel/UAR_scene` checkpoint was pinned at revision
`89713b0`, its remote implementation inspected, and then substituted for TF-IDF
on the same 600 rows (`pdnc_luar_character_selector__pilot.json`). It built
profiles from up to eight explicit baseline quotes and changed only generic
answers behind the same 0.05 margin. It overrode 78 rows, gained 8, and lost 20:
**346/600 to 334/600, p=0.0357 in the wrong direction**. Production stays
unchanged. This rejects cheap nearest-profile LUAR reranking; it does not test
the paper's substantially larger jointly trained BookNLP integration.

**The "sixth author" was already in the artifacts — 2026-09-12.** The Austen
comparison above ends by saying a sixth author remains untested. It does not:
`adapter_author_heldout_balanced` excluded Austen, Chopin **and Doyle** from
training, and the 2,494-row result at the top of this section pools two books
by those other two authors. Read per book from
`pdnc_new_adapter_adapter_author_heldout_balanced_full_b5.json`:

| held-out author | book | rows | base | balanced | delta |
|---|---|---:|---:|---:|---:|
| Doyle | The Sign of the Four | 640 | 65.8 | 79.4 | **+13.6** |
| Chopin | The Awakening | 584 | 82.7 | 94.9 | **+12.2** |
| Austen | Pride and Prejudice | 1,270 | 79.3 | 91.3 | +12.0 |

Doyle's roster was clean (the `_group`/`_unknowable` defect recorded above
touched only *The Awakening*), so +13.6 on *The Sign of the Four* is a
held-out-author number with no caveat, on the hardest base rate of the three.
Measured: the adapter's gain on two non-Austen authors it never saw (+12.2,
+13.6) matches its gain on Austen (+12.0 here, +9.4 across the five) and on
its own training novels (+9.3). Inferred: the transfer is not tied to the
Austen register. What this still leaves open is unchanged from before —
Chopin's number carries the roster caveat, all three books are the
top-third-easy ones, and the 25-book base-model gap (71.0 vs 83.6) is a
statement about the base model, which no adapter measurement here addresses.

#### Adapters trained on nothing but PDNC transfer to the light novels — 2026-09-12

The 1.3 question has so far been asked in one direction: does what was built
on the four Japanese novels hold on English public-domain ones? Two Qwen3-14B
adapters trained **only** on PDNC (`qwen3_14b_pdnc_adapters_20260907`, r16
seed 20260905 and r32 seed 20260904 — no light-novel row in either) were scored
on the four-book light-novel gold under the 1.1 schema-checked harness
(`lora_serving_eval__qwen3-14b-pdnc-r16-…` / `…-r32-…-20260911.json`):

| arm | pooled | local_series_0103 | local_tag_04 | local_series_0016 | owari3 | paired |
|---|---:|---:|---:|---:|---:|---|
| base | 44.3 | 53.8 | 53.4 | 37.6 | 22.2 | — |
| PDNC-only r16 | **53.8** | 68.3 | 54.5 | 48.9 | 22.8 | +95/−22, p = 5e-12 |
| PDNC-only r32 | 53.4 | 68.8 | 58.0 | 42.1 | 23.5 | +94/−24, p = 6e-11 |

Measured: +9.5 and +9.1 points on books, a language and a translation register
the adapters never saw, against +14–15 for the adapter that did see light
novels (Qwen mixed, 1.1). Inferred: roughly two-thirds of the light-novel gain
is task learning that transfers across corpora, and the rest is corpus-specific.
The gain is not uniform — local_series_0103 takes +14.5 and local_series_053 +0.6 —
so the transfer claim is a pooled one, and local_series_053 gets nothing from
it. This is evidence that the skill moves between corpora; it is not the
clean ≥3-book held-out number this goal's target asks for, which still has
not been produced.

**Target — a clean held-out number on ≥ 3 books, within 5 points of the
development books' figure.**

---

## 2. Voice — does it sound like the target speaker

#### First evidence outside English and Japanese-in-translation

Everything else on this page is four Japanese light novels in translation and
three English classics. On 2026-08-21 the syntactic-frame method behind #372
was rewritten for Chinese word order — English attributes after the quote,
Chinese before it — and measured on JY-QuotePlus, 8,144 quotations from a Jin
Yong novel (`chinese_attribution_frame.py`):

| | fires | accuracy where it fires |
|---|---|---|
| Chinese, addressee-aware | **41.8%** | **.9753** |
| English trigram on PDNC | 4.0% | .9899 |

The frame sits adjacent to the quotation on **92.9%** of Chinese quotations
against 4.0% in English, so the METHOD generalises and reaches ten times as far
while the PATTERN does not transfer at all.

This says something about the corpora as well as the method: a task whose
attribution frame is adjacent 92.9% of the time is not the same task as one at
4.0%, which is part of why published scores on different corpora cannot be
ranked against each other (`external_comparability.json`).

The corpus is fetched locally and not vendored — it carries no licence and
annotates a novel still in copyright.

#### The rights-clean adapters on the smallest quants, and on eight held-out PDNC novels — 2026-09-20

The michel2-shape rights-clean adapters (20 PDNC novels + RiQuA + DraCor
prose; public on the Hub) were served paired, base → adapter on one server,
across each base's quant ladder under the product prompt. On the four-book
fixture the dense **Qwen3.8-27B** adapter's gain grows as the quant shrinks —
Q4_K_M 0 (reasoning on) / +0.9 (off), Q3_K_XL **+1.3**, IQ2_XXS **+2.6** — and
the **Qwen3.6-35B-A3B** adapter helps only at IQ1_M with reasoning off
(**+3.0**, +65/−42) and is flat-to-negative with reasoning on at every rung
(−2.5 / −0.4 / −0.9 / −2.2 at Q4_K_XL). On Emma (held out) the Qwen3.8 adapter is at the
ceiling either way (99.1 / 99.7 base); the A3B adapter moves Emma by ±2 in
either direction by reasoning mode. The Qwen3-14B adapter, the one with the
large four-book gain (+8.6 / +8.8 under `default`), is **84.3 → 84.3 (0)**
over nine PDNC novels under `michel2_full` after **67.6 → 72.6 (+5.0)** under
`default`: Emma 89.6 → 95.9 but Pride and Prejudice 88.9 → 77.0 — the
adapter and the product prompt supply the same information, and the
adapter's `default`-shape training does not carry. One defect surfaced on
the PDNC rosters (which carry aliases): the A3B adapter copies the roster
line back (`EMMA (also: EMMA WOODHOUSE, …)`) on up to 12% of rows; the app
reads that as the main form since #625, the harness scores it as the model
wrote it, and RECIPES carries both numbers. Full table in RECIPES §"The same
ladder with the michel2-shape rights-clean adapters". Evidence —
`lora_serving_eval__qwen38-27b-{q4-k-m,q3-k-xl,iq2-xxs}-rightsclean-michel2-adapter-tnr4-*-20260917.json`,
`lora_serving_eval__qwen36-35b-a3b-{iq1m,iq2xxs,iq3xxs,q4kxl}-rightsclean-michel2-adapter-tnr0-*-20260917.json`,
`lora_serving_eval__qwen3-14b-rightsclean-{default,michel2_full}-tnr2-pdnc9lite-low-schema-20260917.json`.

### 2.1 Speaker similarity against a human ceiling

> **What this is.** The app can imitate a specific narrator's voice. This
> measures how close the imitation gets to the real person.
>
> **Why it matters.** It is the difference between "that sounds like a computer
> doing an impression" and "that sounds like her". But a similarity score on its
> own is meaningless — is 0.75 good? There is no way to know. So we also measure
> the same narrator against *herself*, reading different material. That is the
> ceiling: no imitation should beat a person being herself. Every score is read
> as a percentage of that ceiling.
>
> **Why 95% is reachable.** Japanese is already at 98% and English at 93%. This
> is not a hoped-for leap; it is bringing the weakest language up to where the
> strongest already sits.

**Metric** — ECAPA cosine similarity (a standard voice-fingerprint comparison),
generated vs the human reading, read against `human_vs_human` (same narrator,
different held-out line).
**Probe** — `app/experiments/ljspeech_score.py`.
**Current** — 2026-08-06, 150 held-out lines per language:

| language | ceiling | zero-shot clone | LoRA | clone as % of ceiling |
|---|---|---|---|---|
| English | 0.809 | 0.757 | 0.690 | 93% |
| Japanese | 0.796 | 0.779 | 0.755 | 98% |
| Chinese | *0.691 — anchor invalid* | 0.765 | 0.720 | — |
| English, second reader (Hi-Fi TTS 9017, 2026-09-13) | 0.751 | 0.646 | 0.555 | **86%** |

The second English reader (`hifitts_9017_score.json`, 150 held-out lines,
same instrument; built for 2.9) reads further from the target than LJSpeech
on both arms — clone 86% of ceiling, LoRA 74% — with a 5.2 s clone prompt,
inside the short-prompt band the next paragraph names. One reader, one
prompt; it widens the English gap, it does not explain it.

**Every eval set clones from a reference below the published useful range,
measured 2026-08-20** (`reference_audit.json`). Qwen's own cloning guide puts
the band at 10–15s and describes quality as "roughly linear from 3 to 15
seconds"; the BSC Wildspoof 2026 submission measured speaker similarity
degrading as prompts shorten. Ours: **aishell3 3.45s, kokoro 5.17s, ljspeech
6.15s** — all three in the bottom quarter of that range, and the shortest is
Chinese. The seven library voices are better at 8.3–11.0s, five of seven inside
the band and none above 11s.

This is an input we control and the audio to lengthen it already exists, so it
is the cheapest untried lever on this goal. One caution from the same
literature, worth stating so it is not tried by accident: BSC measured
*enhancing* the reference improving audio quality (UTMOS 3.51 → 3.89) while
**degrading** speaker similarity (SECS 0.35 → 0.28). Cleaning the reference is
the plausible move that backfires.

**The cheapest lever was pulled on 2026-08-21 and never written here — it
does not close the English gap, and the Chinese arm is invalid (recorded
2026-09-19).** `reference_rebuild.py` gave each eval set a reference that is
long enough and typical of its speaker (3.45/5.17/6.15 s → 11.8/10.8/10.5 s);
the clone arm was regenerated against it and scored with the same
`ljspeech_score` instrument (`longref__{en,ja,zh}_score.json`). 2.6 recorded
what it did to pitch and tract length; this goal's own number was scored the
same day and sat unread in the artifacts:

| language | long-reference clone | ceiling (same run) | % of ceiling | short-reference clone, same anchor rule |
|---|---:|---:|---:|---:|
| English (LJSpeech) | 0.728 | 0.833 | **87%** | 0.757 → 91% |
| Japanese (Kokoro) | 0.799 | 0.835 | **96%** | 0.779 → 93% |
| Chinese (AISHELL-3) | *0.642 — arm invalid* | 0.765 | — | 0.765 — the 2.2 anchor problem: clone equals ceiling, unreadable |

Two things this settles and one it cannot. **Japanese crosses the target
with the long reference** (96% against 95%), the first language to do so on
a valid anchor. **English gets worse, not better** — the long reference cost
the clone 0.029 while the pitch measures in 2.6 improved, so timbre similarity
and pitch fidelity moved in opposite directions on the same input, and a
longer prompt is not the English lever. **The Chinese cell is not a
measurement**: 46 of its 150 clone clips ran past 20 s for lines of 3–4 s
(median output 3.1 s, longest 163.8 s, `dur_ratio` 12.6) — runaway
generation against the concatenated `concat@4x3` reference, and the ECAPA
of a 164-second clip against a 3-second reading says nothing about the voice.
It has to be regenerated before the Chinese row can be read; queued
(`longref_zh_regen`), with the duration guard the product has carried since
goal 3.2. The ceilings in this table are the 2026-08-19 anchors (9.4–10.4 s),
which is why the short-reference numbers differ from the 2026-08-06 table
above; the comparison within each row is on one anchor.

**Target — reach 95% of the ceiling in every language with a valid anchor.**

**A result worth stating plainly: the simple method beat the elaborate one.**
There are two ways to imitate a voice here. "Zero-shot cloning" just listens to
a short sample and mimics it. A "LoRA" is a small trained add-on, built from
many samples over hours of GPU time. The simple method won in all three
languages. That replicates an earlier finding and extends it across languages.

It is a measured comparison, not yet a recommendation — the LoRA is better at
matching the *melody* of speech (how pitch rises and falls) in English and
Chinese, while cloning is better at matching the *timbre* (what the voice
sounds like). The two disagree about which is better, so the question is not
closed.

---

### 2.5 Pitch range, not just pitch shape

> **What this is.** Whether the generated voice uses as much of its pitch range
> as the human did — how far it moves between its lowest and highest notes in a
> line.
>
> **Why it matters.** This is the difference between a reading and a recital. A
> voice can follow every rise and fall of the original and still deliver them
> all within a narrow band, and the result sounds flat — the thing people mean
> when they say synthetic speech is monotone. A listener notices immediately.
>
> **Why nothing caught it until now.** `f0_corr` measures the *correlation* of
> the pitch contour, which stays high when the whole shape is squashed: the ups
> and downs happen in the right places, just smaller. Correlation is deliberately
> blind to scale. So the app measured pitch and missed the flatness.

**Metric** — generated f0 spread (p90 − p10) ÷ human f0 spread, on the same line.
**Probe** — `app/experiments/pitch_quality_probe.py` (calls `pitch_stats`; the
`voice_compare_view` CLI renders a view, it does not report numbers).
**Current** — 100 clips per language, both arms, 0 dropped, 2026-08-08.
**MET ON SPREAD, OPEN ON MEDIAN.** The table below is the f0 *spread* ratio and
every cell is inside 0.90–1.15x. The target's second band is the f0 *median*
within 0.95–1.05x, and English cloning sits at **0.81x** - a voice pitched a
fifth of an octave low for a whole book, recorded further down this section.
A bare "MET." here read as though the goal were finished and nearly got it
promoted on 2026-08-20; the promotion was stopped by re-reading the target.

| set | clone | LoRA |
|---|---|---|
| English | 0.92x | 1.13x |
| Japanese | 0.91x | 1.02x |
| Chinese | 1.03x | 0.96x |

Every cell is inside 0.90–1.15x. At 12 clips this goal read OPEN on two cells —
English clone at 0.83x and Chinese LoRA at 0.81x — and both were sample size:
the same arms measure 0.92x and 0.96x over 100 clips. The 12-clip run's
artifact is not in the evidence tree, so the two runs cannot be reconciled
directly; what is claimed here is only what the n=100 artifact shows.

**The English median failure is real, and one MET cell is shakier than it
looks.** The human-vs-human null described at 2.6 puts English `f0_median`
between 0.9410 and 1.0658 across its whole range, so cloning's 0.81x is not
instrument spread. But the same null flags a cell this goal currently reads as
MET: **Chinese `f0_spread` falls outside its own 0.90–1.15 band on 13.65% of
same-speaker splits** (p5 0.8741, p95 1.1465) with nothing synthesised. The
Chinese spread cells at 1.03x and 0.96x are inside a band the measure cannot
reliably stay inside, so they are weak evidence rather than a clear pass. No
other measure in any language exceeds 0.8%.

**Target — f0 spread within 0.90–1.15x of the human, and f0 median within
0.95–1.05x.**

English cloning also drops median pitch to **0.81x** — a voice pitched a fifth
of an octave low for the whole book. ECAPA rates that same clone *higher* than
the LoRA, because embedding similarity is a timbre measure and this is a pitch
failure.

**THE SPREAD INFLATION IS NOT THE ADAPTERS — measured 2026-09-04.** The
shipped library runs f0 spread at **1.146** against its narrators, stable to
±0.014 over ten seeds, and this goal has read that as something the voices do.
A control arm settles it: the engine's stock voice, never trained on anyone,
rendering the SAME validation clips of the SAME 74 narrators under the same
seed, with only the voice entry swapped (`--control-voice`, one function,
`voice_entry()`):

| metric | adapter | stock voice | difference |
|---|---|---|---|
| `f0_spread_ratio` | 1.1455 | **1.1624** | **−0.017** |
| `f0_median_ratio` | 1.0791 | 0.9614 | +0.118 |
| `vtl_ratio` | 0.9913 | 1.0718 | −0.081 |
| `dur_ratio` | 0.9990 | 1.2974 | −0.298 |
| ECAPA | 0.5903 | 0.0711 | +0.519 |

**A voice asked to imitate nobody inflates spread by 16%, marginally MORE than
the adapters do**, and only **40 of 74** adapters land closer to 1.0 than the
control — a coin flip. Whatever widens pitch spread happens before any adapter
is applied. Retraining voices cannot fix it, and an arm that "improves" spread
by 0.02 has not beaten the null.

**The median row is NOT evidence and must not be read as any.** The control is
ONE voice compared against 74 different narrators, so its 0.961 mostly reports
Ryan's own pitch relative to the average narrator. That comparison is
confounded by the choice of control voice. Spread survives the same objection
because it is within-clip variability rather than absolute pitch, which is why
only the spread row is claimed here.

**The incidental number is the largest in this goal:** ECAPA 0.071 → 0.590, and
duration 1.297 → 0.999. Against a genuine null the adapters are doing most of
the work asked of them; pitch spread is simply not among the things they
control.

Evidence: `ab_test_runtime/experiments/library_fidelity_control_ryan_seed20260925.json`
(arm `control:Ryan`), paired against
`ab_test_runtime/experiments/library_fidelity_seed_20260925_n20_full75.json`.

**A caution, since this section could invite the wrong fix.** The app
deliberately refuses to classify gender from pitch
(`test_pitch_is_not_used_as_a_gender_classifier`), and that decision is right —
male and female f0 distributions overlap heavily. Nothing here labels a
speaker. This asks only whether an arm preserved *that speaker's own* range,
which is a comparison between two clips of one person.

---

### 2.6 Voice quality, the measures the field says matter most

> **What this is.** Three standard measures of how a voice actually behaves:
> **jitter** (cycle-to-cycle wobble in pitch), **shimmer** (wobble in
> loudness), and **HNR** (how much of the sound is clean tone versus noise).
>
> **Why it matters.** They catch a failure nothing else here can: a synthetic
> voice being *too clean*. Human phonation wobbles slightly on every cycle; a
> vocoder often does not. A voice with near-zero jitter sounds subtly
> unnatural even when every other measure looks good.
>
> **Why these three.** A study comparing speakers ranked what actually
> separates voices: jitter first, then F2, then shimmer, then HNR — and
> *duration* among the least discriminative. This project measured ECAPA, f0
> contour, MCD and duration, so it had none of the top four and one of the
> bottom.

**Metric** — jitter, shimmer and HNR of the generated line ÷ the human's, plus
vocal tract length from formant dispersion.
**Probe** — `voice_quality`, `vocal_tract_length` (Praat via parselmouth).
**Current** — all five measures on 100 clips per language, both arms, 0
dropped (jitter/shimmer/HNR 2026-08-08, tract length 2026-08-09). **MET on
jitter and shimmer. MET on HNR after the eval speaker was corrected. OPEN on
tract length, one cell: the Chinese clone arm at 1.064x.**

**IT IS NOT SAMPLE SIZE. Re-measured 2026-08-20 over every clip the corpus has**
(`pitch_quality_probe_n200.json`; 200 requested, 150 available):

| Chinese arm | n=100 | n=150 |
|---|---|---|
| LoRA | 1.032x | **1.0272x** — inside |
| clone | 1.064x | **1.0607x** — outside |

Twice the sample moved the failing cell by 0.003. Sample size was the answer
the last two times a cell of this goal read OPEN - both were measured at n=12
and came inside at n=100 - and it was worth one run to find out whether that
held a third time. It does not.

So this stops being "one cell away" and becomes a statement about the method:
**zero-shot cloning does not preserve Chinese vocal tract length, and the LoRA
arm of the same measure does.** The gap is 1.1% past a 5% band, which is small
and consistent rather than noisy. Closing 2.6 now means either accepting that
cloning misses this cell, or not shipping cloning for Chinese - a product
decision, not a measurement, and the document should not pretend another run
will resolve it.

**The ruler was checked before that decision was taken, 2026-08-20, and it
holds.** "The band is achievable" was an assumption nobody had tested: every
number in 2.5 and 2.6 is a ratio of two medians, and that statistic has a
spread of its own. `instrument_null_test.py` measures it by splitting the
speaker's OWN human recordings into two disjoint halves and computing exactly
the ratio the goal computes — same speaker, same session, nothing synthesised
— over 2,000 random splits at the goal's own n=150.

| null, human vs human | zh `vtl_cm` | en `f0_median` |
|---|---|---|
| median | 1.0000 | 1.0000 |
| p5 – p95 | 0.9888 – 1.0106 | 0.9685 – 1.0326 |
| **full range** | **0.9588 – 1.0337** | **0.9410 – 1.0658** |
| outside its band | **0.0%** | 0.8% |

The Chinese clone's 1.0607x and English cloning's 0.81x both sit **outside the
entire null range**, not merely outside the band. So the instrument is
exonerated and **both failing cells are real measurements of the arm.** The
hypothesis that a 6% miss was formant-estimation noise is refuted, and the
product decision above stands unchanged.

**A mechanism did survive, and it is an input rather than the model.** The
clone arm has exactly one input besides the text, and `reference_audit.py`
(2026-08-20) shows it is unrepresentative in the same direction as each
failure:

| eval set | ref seconds | ref f0 ÷ corpus | ref vtl ÷ corpus | the arm's miss |
|---|---|---|---|---|
| aishell3 (zh) | **3.45** | 1.0028 | **1.0360** | vtl 1.0607x |
| ljspeech (en) | **6.15** | **0.9439** | 1.0704 | f0 median 0.81x |

The reference clip a Chinese clone is built from already has a 3.6% longer
apparent vocal tract than the speaker's own corpus median, and the English
reference is pitched 5.6% below its speaker's median. A clone copies its
reference; if the reference is off-centre, so is the clone. This is a
directional match on two of two, not a demonstration — it does not show the
magnitude follows — but it is cheap to test and it is an input we choose.

| set | jitter | shimmer | HNR |
|---|---|---|---|
| English LoRA | 0.99x | 0.92x | 0.98x |
| English clone | 0.94x | 0.88x | 1.02x |
| Japanese LoRA | 1.11x | 1.07x | 0.97x |
| Japanese clone | 1.09x | 1.07x | 0.96x |
| Chinese LoRA | 0.90x | 0.88x | **1.17x** |
| Chinese clone | 0.98x | 0.89x | 1.08x |

The Chinese LoRA was the "too clean" case at 12 clips — jitter 0.81x, HNR
1.20x. At 100 clips its jitter is 0.90x, inside the band: that half of the
finding was sample size. Its HNR is 1.17x, still outside 1.15 after a fivefold
sample increase.

**Clip length has been ruled out as the cause** (`hnr_length_probe.py`,
2026-08-08), using the two-direction test that settled 2.2:

| condition | clip length | HNR ratio |
|---|---|---|
| Chinese as-is | 3.1 s | 1.1793x |
| Chinese, clips joined | 8.9 s | 1.1818x |
| English as-is | 7.5 s | 0.9806x |
| English, truncated to Chinese length | 3.2 s | 0.9519x |

Nearly tripling the Chinese clip length moves the ratio by 0.0025, and
shortening English to Chinese length does not inflate it — it drifts 0.03 in
the opposite direction to the one a length artifact predicts. Short clips
destroyed the ECAPA anchor and do nothing to HNR, so the two are not the same
defect and 2.2 does not explain this.

**The corpus has been ruled out and the eval speaker has not**
(`corpus_hnr_baseline.py`, 2026-08-08; 40 AISHELL-3 speakers the adapter never
saw, 15 clips each, human recordings only):

| | median HNR |
|---|---|
| AISHELL-3, 40 unseen speakers | **12.02 dB** |
| LJSpeech (English) | 10.83 dB |
| Kokoro (Japanese) | 16.28 dB |
| SSB1585, the Chinese eval speaker | **9.39 dB** |

AISHELL-3 is *cleaner* than LJSpeech, which the English cell passes on, so
"recorded on consumer hardware" explains nothing. SSB1585 herself sits 2.63 dB
below her own corpus median at the **8th percentile** — 3 of 40 sampled
speakers are noisier than she is.

So the denominator is depressed, by the choice of eval speaker rather than by
the corpus. The generated side measures 11.17 dB against AISHELL-3's own 12.02
median: the adapter produces roughly corpus-typical phonation and looks too
clean only because it is divided by an atypically noisy narrator. Against a
median speaker the same audio would land near 0.93x — that number is
arithmetic on two medians, not a measurement.

**Status: CLOSED 2026-08-08.** The Chinese arm was re-run end to end against
**SSB0748**, the speaker closest to the corpus median (12.025 dB, +0.005 off),
with every other setting matched to the original: same trainer, lr 1e-6, 6
epochs, lora_r 64, seed 1234. New adapter, 150 lines, 300 clips, 0 dropped.
Artifacts are on main: `pitch_quality_SSB0748.json`, `aishell3_SSB0748_generate.json` and `corpus_hnr_baseline.json`. (This line used to cite an `agent/asr-hybrid-cjk` branch, which no longer exists on the remote - a closed goal pointing at evidence nobody can fetch. The artifacts themselves were merged and are named here instead.)

| | SSB1585 (9.39 dB, 8th percentile) | SSB0748 (12.02 dB, median) |
|---|---|---|
| human HNR | 9.39 dB | **12.02 dB** |
| LoRA HNR ratio | **1.1669x** (out of band) | **1.0571x** (in band) |
| clone HNR ratio | 1.0839x | 1.1219x |
| jitter | 0.9041x | 0.9457x |
| shimmer | 0.8793x | 0.8885x |

**Every Chinese cell of 2.6 is now inside 0.85–1.15x.** The "too clean" Chinese
LoRA was an artefact of picking an unusually noisy narrator to compare against.

**Where the prediction was wrong, and it matters.** The chain script committed
beforehand predicted ~0.93x, on the arithmetic that the generated side would
stay at 11.17 dB while the denominator rose to 12.02. The generated side did
not stay: the new adapter produces **12.71 dB**. The conclusion held — in band,
speaker selection was the cause — but the specific number was not predicted
correctly, because an adapter trained on a different speaker synthesises
different phonation.

**The unavoidable confound, stated.** Changing the eval speaker necessarily
changes the adapter too; there is no adapter for a speaker without training one.
So this run does not isolate speaker identity from adapter instance on its own.
What makes speaker selection the better explanation is the corpus baseline: 40
speakers the adapter never saw median 12.02 dB, and SSB1585 sat at the 8th
percentile of them. The rerun is consistent with that, not independent proof of
it.

| | SSB1585 (9.39 dB, 8th percentile) | SSB0748 (12.02 dB, median) |
|---|---|---|
| human HNR | 9.39 dB | **12.02 dB** |
| LoRA HNR ratio | **1.1669x** (out of band) | **1.0571x** (in band) |
| clone HNR ratio | 1.0839x | 1.1219x |
| jitter | 0.9041x | 0.9457x |
| shimmer | 0.8793x | 0.8885x |

**Every Chinese cell of 2.6 is now inside 0.85–1.15x.** The "too clean" Chinese
LoRA was an artefact of picking an unusually noisy narrator to compare against.

**Where the prediction was wrong, and it matters.** The chain script committed
beforehand predicted ~0.93x, on the arithmetic that the generated side would
stay at 11.17 dB while the denominator rose to 12.02. The generated side did
not stay: the new adapter produces **12.71 dB**. The conclusion held — in band,
speaker selection was the cause — but the specific number was not predicted
correctly, because an adapter trained on a different speaker synthesises
different phonation.

**The unavoidable confound, stated.** Changing the eval speaker necessarily
changes the adapter too; there is no adapter for a speaker without training one.
So this run does not isolate speaker identity from adapter instance on its own.
What makes speaker selection the better explanation is the corpus baseline: 40
speakers the adapter never saw median 12.02 dB, and SSB1585 sat at the 8th
percentile of them. The rerun is consistent with that, not independent proof of
it.

**Vocal tract length, now at 100 clips per language** (2026-08-09), both arms:

| arm | ratio | | arm | ratio |
|---|---|---|---|---|
| English LoRA | 1.004 | | English clone | 1.029 |
| Japanese LoRA | 1.016 | | Japanese clone | 1.042 |
| Chinese LoRA | 1.032 | | Chinese clone | **1.064** |

Five of six cells are inside 0.95–1.05. **The Chinese clone arm is not**, at
1.064 — every arm shifts the speaker's apparent vocal size slightly *upward*,
and that one shifts it past the target.

**The 12-clip entry claimed 0.98–1.08x and called this MET, but 1.08 was
already outside the 1.05 target.** It was recorded as met against its own
failing number. That is a bookkeeping error, not a measurement one, and it is
the reason this row is now stated per-arm rather than as a range: a range hides
which arm failed.

#### THE REFERENCE WAS THE MECHANISM — measured 2026-08-21

`reference_rebuild.py` gave each eval set a reference that is both long enough
and typical of its speaker (3.45/5.17/6.15s → 11.8/10.8/10.5s, each sitting
almost exactly on its speaker's corpus median). The clone arm was regenerated
against it, 150 lines per language, and scored with the same
`pitch_quality_probe` the committed numbers come from:

| cell | old reference | long reference | band | |
|---|---|---|---|---|
| **zh clone tract length** | 1.0607 | **1.0132** | 0.95–1.05 | OUTSIDE → **inside** |
| **en clone f0 median** | 0.8508 | **0.9551** | 0.95–1.05 | OUTSIDE → **inside** |
| ja clone f0 median | 0.9973 | 0.9910 | 0.95–1.05 | inside → inside |
| zh clone f0 spread | 1.0912 | 1.1571 | 0.90–1.15 | inside → **outside** |

**Both failing cells came inside**, and by margins the human-vs-human null puts
beyond its own spread: that null gives `zh vtl_cm` a full range of 0.9588–1.0337,
so 1.0132 is ordinary and 1.0607 was not.

**Three things this does not say.**

- **Length and typicality changed together**, deliberately, so a difference
  cannot be attributed to either alone. The first question was whether the
  input matters at all; separating the two costs another two arms and is only
  worth it now that the answer is yes.
- **The Chinese spread cell got worse**, and it is the one measure the null
  test flagged: `zh f0_spread` falls outside its own band on 13.65% of
  same-speaker splits with nothing synthesised. A move within a measure that
  unstable is not evidence of anything, in either direction.
- **One run, one reference per language.** The rebuilt reference is the
  candidate closest to its speaker's centre out of 30 considered; whether a
  different draw would do as well is untested.

**So 2.6's Chinese cell should not be closed as "cloning misses this and that
is a product decision" until this is replicated.** The product decision was
the honest reading of the evidence that existed; this is new evidence, and it
points at an input we choose rather than at the method.

**Evidence reconciliation required, 2026-10-10.** The Chinese long-reference
improvement above must not close this goal. `pitch_quality_longref.json`
points to the same `longref__zh_generate.json` manifest that 2.1 identifies
with runaway generation; it records all pairs without drops, and carries no
provenance binding the scored WAV bytes to a particular generation. Shared
paths alone do not prove those bytes were unchanged between scorers. Resolve
that provenance and apply a valid-duration inclusion rule before treating the
Chinese pitch/tract result as confirmation. The existing summaries alone
cannot settle the discrepancy; no new quality measurement is claimed here.

**Target — jitter, shimmer and HNR within 0.85–1.15x; tract length within
0.95–1.05x.**

---

### 2.7 Adapters must not be trained on their own test data

> **What this is.** Keeping some of a narrator's recordings away from training,
> so there is honest material to test the finished voice on.
>
> **Why it matters.** Otherwise there is no way to know whether a voice
> genuinely learned to sound like someone, or simply memorised the specific
> lines it was shown. A student who sees the exam paper in advance tells you
> nothing about what they know.
>
> **Why this is cheap to fix.** The split already exists and is already
> correct — the trainer just doesn't use it.

**Metric** — adapters whose training set includes their validation split.
**Latest recorded inventory and next step.** The 2026-09-29 audit below leaves
**9 contaminated adapters plus 1 without a validation split**. The subsequent
[2026-09-30 two-voice comparison](docs/results/thunder-campaign-2026-09-30.md)
already tested clean candidates for `silky_mezzo_30s_f` and
`silky_alto_40s_f_literary_2` on matched unseen-volume clips. Their identity and
ASR comparisons do not support a blanket improvement or automatic promotion;
perceptual assessment remains pending. The dated counts and queue descriptions
below are history, not a current queue-status check.

**Local verification follow-up, 2026-10-10.** Measured on a local set that is
not in the repo; detailed inventory and comparison proof remain private.
Review the existing candidate assets and published matched comparisons before
scheduling more training or sourcing replacement data. Listening approval is
still needed, and differently conditioned comparisons must remain separate.
The published measurements above do not support blanket promotion.

**Audited from the datasets themselves, 2026-09-28**
(`voice_val_contamination_audit_20260928.json`, `app/experiments/voice_val_audit.py`):
each shipped adapter's dataset zip found by name or by its stored reference text, and its
`num_samples` compared with the zip's train/ and val/ counts. Of 75: **50 clean**
(trained on train/ only), **15 trained on their own val clips** — the 8 known 200-clip
adapters plus **7 of the 8 smaller datasets whose val handling was unchecked**
(24 = 22+2, 88 = 80+8, 81 = 73+8, 116 = 105+11, 130 = 117+13, 170 = 153+17, 188 = 170+18),
**1 with no val split at all** (`warm_baritone_40s_m_gothic`: 2 clips), and 9 whose dataset
is not on disk (8 at 180, consistent with the split but unverified; 1 at 200). The
never-run `contamination_20260919.sh` (all 28 jobs refused 2026-09-20, dirty tree) is
re-queued as `goal27_retrain_20260928.sh`: unseen-volume pairs for the 4 clean retrains that
passed their gate, tight rebuilds for 4 that failed it, and train-split retrains plus
unseen pairs for the 7 small datasets. Promotion waits for the owner, through
`promote_adapters.py --gate-campaign unseen`. `velvety_mezzo_30s_f_gothic` and the 2-clip
voice need new source data.
**Current** — every dataset zip splits **180 train / 20 val with zero
overlap**, and the trainer now uses the split. **Re-audited 2026-09-29** over all 75
shipped adapters with `tools/audit/audit_adapter_training_split.py --verify-hash`, which
reads each adapter's own training metadata (its `checkpoint_sha256` matches the weights on
disk for all 75): **61 trained on 180 clips, 6 on all 200, 8 on other counts** (188, 153,
117, 105, 88, 73, 24, 2). Read against the 2026-09-28 inventory above, which matched the
smaller datasets to their zips' train and val counts: the 2026-09-29 unseen-gate promotion
(#695) put four of those eight at exactly their datasets' **train-split** counts, so they
are clean retrains: 153 (170 = 153+17), 117 (130 = 117+13), 105 (116 = 105+11) and 73
(81 = 73+8). The other three still sit at their datasets' full counts, train plus val
(188 = 170+18, 88 = 80+8, 24 = 22+2), so they remain trained on their own val clips, and
the 2-clip voice still has no val split. **OPEN: 9 trained on their own val clips (the 6 on
all 200 and those 3) and 1 with no val split**, down from 15 plus 1 on 2026-09-28. The 6:
`husky_baritone_20s_m_supernatural`, `husky_baritone_40s_m_2`, `silky_alto_40s_f_literary_1`, `silky_baritone_45s_m`, `velvety_mezzo_30s_f_gothic`, `warm_alto_50s_f_gothic`. The 3: `silky_alto_40s_f_literary_2` (188),
`silky_mezzo_30s_f` (88) and `breathy_baritone_30s_m_fantasy` (24). **The manifest overstates
the 200-clip count:** its `sample_count` says 15 at 200, but for 9 of them
(`husky_soprano_20s_f` and eight others) the adapter's own metadata, hash-matched to its
weights, says 180, so count from the adapters' own metadata, not the manifest.

**Evidence** — the identity gate re-ran on **2026-08-18 over all 67 adapters**
that carry a dataset path, scoring each against its own held-out val clips:
**59 passed, 8 failed** the 0.45 threshold, median 0.634. Every artifact is
`gate_promote__<adapter>.json` and now carries a commit, a clean-tree flag and
a harness hash — for example `gate_promote__crisp_mezzo_30s_f.json` (0.556,
pass) and `gate_promote__warm_alto_50s_f_gothic.json` (0.034, fail). The 87
artifacts this goal previously rested on had no provenance at all.

**The prior run of that gate measured nothing and said it had.** On
2026-08-17 all 67 adapters failed with `System error` opening val clips that
were readable throughout: the ECAPA subprocess runs with `cwd=app/`, so the
relative dataset path resolved against the wrong directory. The chain printed
`REGATE COMPLETE` and exited 0. Both are fixed — absolute paths at the cwd
boundary, and a strict gate that fails when the parts do — but any figure
quoted from that run is a figure from zero measurements.

The eight failures are being re-checked before anything is retrained: on
2026-08-07 all five failures of that day recovered on a rerun, two to ~0.67,
so failing twice is a different claim from failing once.

**Where the remaining twelve stand, 2026-08-16.** All 21 were retrained on the
honest split and independently gated; 9 were promoted with a rollback receipt,
including one voice that went 0.09 → 0.57. The twelve left need three
different things, and only one of them is more training:

- **1 rescued, promotable now.** `breathy_alto_50s_f_fantasy` failed at
  reference-rank 1 (0.404) and passed at rank 2 (**0.503**), against a
  contaminated shipped score of 0.291.
- **5 exhausted on reference choice.** The other rank-1 failures were retrained
  at rank 2 and went 0.056→0.077, 0.112→0.112, 0.089→0.054, 0.100→0.042,
  0.229→0.165 — four of five *worse*, all still far below the 0.45 bar, moving
  ±0.06 with no direction. Two reference choices have now failed to move them.
  **The lever is spent**, and the remaining explanation is the source data
  rather than the recipe: these datasets need rebuilding or retiring, not
  another retrain.
- **6 blocked by a comparison that cannot be made fair.** These passed their
  gate and were refused only for not beating their shipped score. That score
  was measured on clips the shipped adapter trained on — and re-measuring it
  does not help, because **a contaminated adapter has no held-out data by
  definition**: the retrain's 20-clip val split is training material for the
  shipped adapter and genuinely unseen for the clean one. Asked on
  2026-08-16, the re-measurement reproduced the original score to four
  decimals for all six. The clean adapters lose by 0.02–0.06 on clips their
  rival memorised, which is the expected result of a rigged comparison and not
  evidence they are worse. Settling it needs clips **neither** adapter ever
  saw — a different recording of the same narrator, or a slice withheld before
  either was trained.

  **THAT DATA EXISTED THE WHOLE TIME. Corrected 2026-09-04.** This document
  said "no such data exists today", and the claim was never checked. Each
  dataset zip is a 200-clip slice of an audiobook that had been segmented into
  dozens of 200-clip volumes, and matching the trained clips back by their
  audiobook `(start, end)` offsets — which survive the renumbering a merge
  applies to sample names — shows **the entire 75-adapter library was built
  from one volume per narrator**: 75 of the 82 deduped datasets are `_vol01`,
  and `local_series_104_char1` is all 200 clips of source volume 15, with
  **zero** overlap against any other volume. Fifty-one further volumes of that
  narrator, **10,147 unique clips**, had never been used by anything.

  This is a Rule 19b failure of the expensive kind: it did not produce a wrong
  number, it stopped the search, and it sat in the Priority list as a blocker
  for three weeks.

  `build_unseen_holdout.py` assembles the held-out sets. It drops the whole
  contributing volume rather than only the matched clips — a neighbouring clip
  of a seen passage is the same scene and often the same sentence continued —
  deduplicates the repeated metadata listings each zip carries, and refuses
  when a trained clip traces to no known volume, since that would mean some
  volume's clips were sitting in the pool labelled unseen.

  **THE FIRST GUARD COUNTED THE WRONG THING, corrected 2026-09-04.** Volumes
  are only safe to draw from when the candidate is the same VOICE, and the
  first version asked instead how many datasets dedup produced for the book,
  refusing above one. That number tracks how many CONTIGUOUS per-actor blocks
  the chunking happened to produce, not how many people are in the recording:

      book                       within-vol  between-vol   truth
      local_series_104           0.824       0.965      1 narrator
      Dracula [Audible Edition]     0.700       0.558      9-voice cast, caught
      local_series_301 ("Various")       0.528       0.619      cast, PASSED as 1 voice
      local_title_002-- (two named narrators)    0.728       0.745      ambiguous, PASSED

  Dracula was caught only because it is epistolary — long contiguous stretches
  are one actor, so its volumes cluster. **A cast whose actors alternate puts
  all of them in every volume, the volumes then resemble one another, and
  cluster-counting waves it through.** local_series_301 did exactly that.

  The guard now asks the question directly, per pair — how similar is this
  candidate volume to the volume the adapter trained on — and records the
  figure for every volume so the threshold can be re-judged rather than
  trusted. Rerun over the six candidates:

  | adapter | book | volumes dropped as a different voice | pool |
  |---|---|---:|---:|
  | breathy_tenor_50s_m_fantasy | local_series_104 | 0 of 51 | 10,147 |
  | husky_baritone_40s_m_scifi | Nightfall and Other Stories | 0 of 31 | 6,175 |
  | husky_tenor_30s_m_literary | local_series_180 | 0 of 19 | 3,770 |
  | breathy_baritone_40s_m_military_2 | local_source_028 of Bones | 0 of 18 | 3,529 |
  | silky_baritone_40s_m_scifi | local_series_179 | **6 of 33** | 5,348 |
  | husky_tenor_30s_m | local_series_301 | **16 of 17** | **200** |

  **`husky_tenor_30s_m`'s holdout was drawing other narrators**, at 0.326–0.859
  similarity to its own trained volume, and the old guard had passed that book
  as a single voice. Any figure measured against it is void.

  **The threshold is calibrated, not chosen.** Across these six, the clean
  books put every sibling volume at 0.919–0.992 against the trained one while
  the two contaminated reach down to 0.326 and 0.793. 0.85 sits in the empty
  band between, as the identity gate's 0.45 does. It is a six-book calibration
  and should be revisited when a seventh disagrees. A volume the dedup run
  never embedded is dropped as **unjudged** rather than assumed either way, and
  the builder refuses outright when the trained volume itself was never
  embedded.

  **MEASURED 2026-09-04, and the clean adapters win.** 12 runs, 20 unseen
  lines each, on the local card:

  | adapter | shipped | clean | delta | |
  |---|---:|---:|---:|---|
  | husky_tenor_30s_m_literary | 0.6576 | **0.6865** | **+0.0289** | real pair |
  | husky_baritone_40s_m_scifi | 0.5509 | **0.5781** | **+0.0272** | real pair |
  | husky_tenor_30s_m | 0.2533 | 0.2771 | +0.0238 | real pair, **holdout void** |
  | breathy_tenor_50s_m_fantasy | 0.5693 | 0.5693 | **+0.0000** | control |
  | silky_baritone_40s_m_scifi | 0.6210 | 0.6210 | **+0.0000** | control |
  | breathy_baritone_40s_m_military_2 | 0.6275 | 0.6275 | **+0.0000** | control |

  **The three controls are what make the two results readable.** Those pairs
  turned out to be the same weights twice — the adapters had already been
  promoted, and the candidate list came from `decontaminate_batch*` artifacts
  that predate the promotions. Each returned a delta of **exactly zero** across
  20 generated lines, so the harness contributes no measurement noise at this
  precision and a +0.027 difference is signal rather than scatter. What began
  as three wasted arms is the positive control the comparison needed.

  So on clips **neither** adapter had seen, the honestly-trained adapter beat
  the contaminated one in both valid pairs, by +0.029 and +0.027. The refusal
  those adapters were blocked by was an artefact of scoring them on clips the
  shipped adapter had memorised, exactly as this goal suspected but could not
  previously show.

  **What this does NOT establish**, and the limits are larger than the result:

  - **Two valid pairs.** Not six: three were degenerate and one holdout is void.
  - **The absolute numbers are not comparable to the 0.45 gate**, or to library
    scores. Different volumes of one audiobook carry different mixtures of
    narration and performed character voices, so both arms are scored against a
    related but not identical distribution. `verify_adapter_identity.py` prints
    a PASS/FAIL verdict against 0.45; that verdict is meaningless here. Only
    the paired delta means anything.
  - **"The clean retrain" is not one object.** Up to three retrain campaigns
    exist per adapter (`decontaminate`, `reference_rank1_all21`,
    `retrain_honest`), and the chain picked one per adapter without recording
    which. Choosing by score afterwards would be selection on the outcome, so
    the rule must be stated and the hash stamped before this is extended.

  **PROMOTED 2026-09-19.** `promote_adapters.py --gate-campaign unseen`
  (#615) read those pairs back from the `unseen_gate__*__{clean,shipped}`
  artifacts and installed the two real winners — husky_tenor_30s_m_literary
  0.658 → 0.686 and husky_baritone_40s_m_scifi 0.551 → 0.578 — refusing the
  three zero-delta controls ("clean does not beat shipped") and husky_tenor_30s_m
  (gate FAIL at 0.45, holdout void). Originals backed up, receipt
  `ab_test_runtime/promotion_backups/20260919_165610.json`; the manifest now carries
  `retrained_at`/`gate_ecapa` and sample_count 180 for both. The library was
  restored from `Om22s/alexandria-attribution-adapters/voice-adapters/` the same
  day (75/75 dirs verified) — the promoter had nothing to replace until then.
  The remaining 18 sample_count-200 adapters wait on `contamination_20260919.sh`
  (unseen comparisons for 12, tight rebuilds for 5), queued behind the local
  matrix.

| trained on | adapters |
|---|---|
| all 200 clips, including its own val split | **21** |
| 180, the train split only | 46 |
| some other count (24, 81, 88, 116, 130, 170, 188) | 8 |

The remaining 21 adapters' held-out scores are measured partly on clips they
were trained on, and should be read as an upper bound rather than a held-out
result.

**Thirteen-seed fidelity replication, 2026-08-22–23.** The shipped-library
probe was repeated on 13 independent validation draws (`lines=20`), producing
234 seed-adapter measurements for the 18 adapters whose source data is still
available. Three voices remained catastrophically low on every draw:

| adapter | mean ECAPA | range | seeds |
|---|---:|---:|---:|
| `velvety_mezzo_30s_f_gothic` | 0.068 | 0.047–0.093 | 13 |
| `silky_baritone_45s_m` | 0.092 | 0.070–0.119 | 13 |
| `husky_baritone_20s_m_supernatural` | 0.119 | 0.075–0.160 | 13 |

The overall seed-adapter median was 0.583. These three failures are therefore
**ONE OF THE THREE IS NOT A DEFECT AT ALL - 2026-09-05.**
`husky_baritone_20s_m_supernatural` scores **0.509 and PASSES** when gated on
clips voice-verified against its own trained volume, against the 0.160 recorded
here. `warm_baritone_50s_m_gothic` moves 0.432 -> **0.508**, also a pass.

**Twenty-one draws agreeing is one measurement repeated, not twenty-one
measurements.** Every seed drew from the SAME dataset's val split, and those
splits predate the same-voice guard added the same week - the one that found
local_series_301 has twelve narrators and 16 of its 17 volumes are a different voice
from the trained one. A val split carrying wrong-speaker clips scores a correct
adapter against somebody else, identically on every draw. Replication tests the
sampling, never the frame.

**It is NOT a systemic fault, and the direction is why.** All nine sub-0.45
adapters re-gated on voice-verified clips (`rescore_vf__*.json`):

| adapter | library | voice-filtered | |
|---|---:|---:|---|
| velvety_mezzo_30s_f_gothic | 0.079 | 0.051 | fail |
| husky_baritone_20s_m_supernatural | 0.160 | **0.509** | **PASS** |
| warm_baritone_30s_m_3 | 0.336 | 0.095 | fail |
| warm_baritone_40s_m_1 | 0.338 | 0.228 | fail |
| husky_tenor_30s_m | 0.367 | 0.370 | fail |
| breathy_alto_50s_f_fantasy | 0.398 | 0.367 | fail |
| crisp_mezzo_30s_f | 0.426 | 0.132 | fail |
| warm_baritone_50s_m_gothic | 0.432 | **0.508** | **PASS** |
| silky_baritone_45s_m | 0.103 | *refused* | pool too small to verify |

Five fell, three rose. A contaminated split depresses scores uniformly - an
adapter trained on the right voice scores low against the wrong one - so a
one-directional story does not fit. What fits is that a single 20-clip split is
unstable for these adapters in BOTH directions, a property of the failing tail
rather than of the corpus.

**What this touches.** Anything reading
`library_fidelity_seed_20260914_n20.json` inherits that instability, including
`dataset_tone_spread`'s r=0.58, which takes its ECAPA axis from that file and
should be re-run against corrected scores before being leaned on further.

**The selection experiments are unaffected.** `build_tight_dataset` builds its
own held-out set and filters by voice similarity against the trained volume, so
control, middle, tight and half were never scored on unverified clips. The
100-beats-200 result, the monotonic curve and the quality dissociation stand.

**A rebuild does not rescue them.** Tight-selection rebuilds of five of the nine
gave 3 of 5 improved, mean +0.093, Wilcoxon p=0.63 - directionally consistent
with the +0.100 predicted for weak baselines, and far too few books to claim it
(`tight_rebuild__*.json`).

stable defects, not unlucky validation samples. The probe could not measure
56 of 75 adapters, and one more adapter has no validation clips. That is a
coverage limit on this replication, not a pass for those voices and not a new
goal.

**Extended to 21 seeds, 2026-08-30**, adding eight overnight draws: 378
seed-adapter measurements, still over the same 18 adapters. Artifacts are the
21 files matching `library_voice_fidelity_seed_*_n20.json` and
`library_fidelity_seed_*_n20.json` in `ab_test_runtime/experiments/`.

**The stated cause of the 56 was wrong, and it is now fixed.** This document
said their "source zips are absent". They were not: all 101 sat in the
configured directory the whole time. A retrain's reference sample lives at
`<campaign>/<adapter>/data/ref.wav`, and `adapter_sources` took the dataset
from the directory holding it — so 54 adapters reported the literal string
`data` and 2 reported `train`, and no zip matched.

`training_meta` was not at fault either: `ref_sample_audio` faithfully records
where that sample sits. The INFERENCE from it was wrong, while `manifest.json`
had recorded `dataset_id` per adapter all along. The probe now reads that,
checked first against every adapter whose path-derived name was already a real
dataset — **19 of 19 agree, none disagree**. With it, **75 of 75 adapters
resolve to a dataset that finds its zip, against 19 before**.

**The full-library re-run completed 2026-08-31.** On seed 20260914 at up to 20
validation lines per adapter, `library_fidelity_seed_20260914_n20.json` scores
**74 of 75 adapters over 1,417 generated/reference pairs**; the remaining
adapter explicitly reports `no val clips`. Sixty-seven adapters supplied all
20 pairs and seven supplied 2–18, so the latter estimates carry less support.
The adapter-level ECAPA median is **0.626** and 9 adapters fall below 0.45.
The three failures stable over the earlier 21 seeds remain the bottom three:
`velvety_mezzo_30s_f_gothic` **0.079**, `silky_baritone_45s_m` **0.103**, and
`husky_baritone_20s_m_supernatural` **0.160**. This widens coverage; it does
not remove the contamination caveat above because the shipped adapters heard
their validation lines during training.

**THE FIRST VARIABLE THAT PREDICTS WHETHER AN ADAPTER WORKS — 2026-09-04.**
The 2026-08-07 audit established that training settings explain none of the
0.027–0.737 ECAPA range: lr, sample count and epochs identical, final loss flat
at ~4.1 across all of it. The cause is upstream of training, and it is now
measured.

The owner's account of the original pipeline supplies the mechanism. Two book
shapes go through it and are not distinguished: **one narrator performing many
characters** yields a single dataset that is internally a mixture of tones,
while a **cast production** is a mixture of different people. *One narrator is
not one voice.*

**Book type is not the variable, and that was tested first.** 39 of 75 adapters
(52%) come from a book dedup found more than one voice in, and the five REBUILD
adapters are 3 of 5 (60%) — chance. So the mixture is measured **directly, per
dataset**, from the dedup run's own cached ECAPA embeddings (1,281 volumes ×
150 clips, `dedup_analysis/embeddings_cache.pkl`) — no audio re-embedded, no
GPU taken. `tightness` is each dataset's mean cosine to its own centroid.

    tightness vs adapter ECAPA    r = 0.584   p = 4.8e-08   (n=74)
                                  Spearman rho = 0.562  p = 1.9e-07

**AND THE CORRELATION IS CARRIED BY ITS BOTTOM NINE — 2026-09-05.** The ECAPA
axis comes from `library_fidelity_seed_20260914_n20.json`, which scores every
adapter on its own dataset's val split - splits predating the same-voice guard.
Re-gating the nine sub-0.45 adapters on voice-verified clips moved eight of
them, so `tone_spread_sensitivity.json` asks what that does to r:

| reading | r | p | n |
|---|---:|---:|---:|
| as published | +0.584 | 4.8e-08 | 74 |
| eight corrected scores substituted | +0.513 | 3.0e-06 | 74 |
| **the nine failing adapters dropped** | **+0.214** | **0.087** | **65** |

**Substituting barely moves it**, so r is not fragile to the points known to be
wrong. **Dropping the failing tail collapses it below significance.** Among the
65 adapters that already work, tightness predicts very little.

**So the claim needs rewording, not withdrawing.** This is not "tightness
predicts adapter quality across the library". It is **"tightness separates the
broken from the working, and says little among the working"** - and those argue
for different actions: the first for tightening every dataset, the second for
using tightness as a triage signal. The selection experiment found the same
shape from the other side, where the gain was +0.100 on weak baselines against
+0.010 on strong ones.

**The uncomfortable part.** The nine adapters carrying the correlation are the
same nine whose measurements are least stable - five of the eight re-gated
moved DOWNWARD, so their scores were unstable rather than uniformly depressed.
A sensitivity test cannot fix that; only re-gating all 75 on voice-verified
clips can, and that is queued.

Nothing measured experimentally is affected: the selection arms built their own
voice-filtered held-out sets.

| | |
|---|---|
| failing adapters (<0.45) whose dataset is in the loosest quartile | **8 of 9** |
| tightest-quartile datasets that produced a failing adapter | **0 of 19** |
| loosest-quartile datasets that still scored 0.6 or better | 7 of 19 |

**The prediction is asymmetric, and saying so is the useful part.** A tight
dataset has never produced a failure here; a loose one usually but not always
does. That is a screening test, not a verdict — it would have flagged 8 of the
9 before any GPU time was spent, and it would have been wrong about 7 voices
had it been used to refuse them.

**It is not ECAPA agreeing with itself.** Tightness and the fidelity score come
from the same embedding model, so the correlation could have been an artefact
of the instrument. It survives against measures ECAPA plays no part in:

    tightness vs |vtl_ratio - 1|         r = -0.388   p = 0.001
    tightness vs |f0_median_ratio - 1|   r = -0.380   p = 0.001
    tightness vs final_loss              r = -0.201   p = 0.086  (null)

Vocal tract length and f0 are signal analysis. Looser datasets produce adapters
whose pitch and vocal-tract characteristics drift further from the target,
measured independently of speaker embeddings. Loss stays blind to all of it, as
it has been to everything else in this goal.

**Dating the library, since "can we do better now" needs a baseline.** All 75
datasets were built on **2026-06-03**; 19 adapters still carry weights from
that day and 56 were retrained across 2026-08-07/11/15/16. The June group's
median ECAPA is 0.591 against the August group's 0.633, but **that comparison
is confounded** — the August group was selected for retraining precisely
because it was contaminated, so it is not a before/after. What is not
confounded is what exists now and did not in June: the trainer honours the
180/20 split, an identity gate refuses voices that resemble nobody, and this
tightness screen flags 8 of 9 failures before any GPU time.

**AND CHOOSING TIGHTER CLIPS ACTUALLY WORKS — measured overnight 2026-09-05,
54 books.** The r=0.58 above is a correlation over datasets nobody chose. This
is the intervention: two arms drawn from ONE pool at the SAME size, differing
only in selection - 200 at random against the 200 nearest the pool centroid -
scored on a shared held-out set reserved before either arm was drawn, so
neither trained on it.

| | |
|---|---|
| tight arm better | **35 of 54** |
| control better | 19 |
| mean delta | **+0.0550** |
| median delta | **+0.0433** |
| Wilcoxon signed-rank | **p = 0.00058** |
| sign test | p = 0.0402 |

**Trimming the five largest swings each way makes it STRONGER** - mean +0.0447,
p = 0.00008 - so this is a broad shift rather than a few dramatic books
carrying an average.

**The gain lands almost entirely on the datasets that were worst to begin
with**, which was not designed for and is the more useful half:

    control score vs gain      r = -0.598   p < 0.0001
    weak baselines  (n=27)     mean gain +0.1002   21/27 improved
    strong baselines (n=27)    mean gain +0.0097   14/27 improved

On an already-good dataset selection buys nothing. On a bad one it buys +0.10.
**Six adapters crossed the 0.45 usability gate that were below it, against one
that fell back.** This is a rescue mechanism, applied where it is needed and
skipped elsewhere - and it costs a sort, not a retrain and not a rebuilt
dataset.

**AND THE CURVE IS MONOTONIC, NOT A THRESHOLD — third arm measured
2026-09-05, 54 books carrying all three.** The question was whether the gain
comes from avoiding the worst clips (predicting middle ~= tight) or from
tightness itself (predicting tight > middle > control). It is the second, and
the second half of the tightening does MORE work than the first:

| step | mean | wins | Wilcoxon |
|---|---:|---:|---:|
| control -> middle | +0.0241 | 27 of 54 | **p = 0.494** |
| middle -> tight | **+0.0309** | **43 of 54** | **p = 0.00002** |
| control -> tight | +0.0550 | 35 of 54 | p = 0.00058 |

    control 0.5226      middle 0.5467      tight 0.5776

The arms' realised tightness on one definition - cosine to each arm's own
centroid - is 0.815 / 0.868 / 0.918 on local_series_104, evenly spaced by
construction. `build_middle_arm.py` first recorded 0.862 for the middle,
measuring against the POOL centroid instead: a different statistic under the
same key. The gap is small (0.006 here) and changes nothing about the result,
which is an ECAPA comparison of trained adapters rather than of these numbers -
but two arms' figures were not comparable and both builders now use the one
definition.

Random to mid-tightness is a coin flip - 27 of 54, indistinguishable from
nothing. Mid to maximum wins 43 of 54 at p=0.00002, the strongest signal in the
experiment. **So selection should take the tightest clips available rather than
merely exclude the worst.**

**This corrects the reading recorded above.** That flat dose-response
(r=-0.011, p=0.94) measured the wrong thing: how far apart two arms happened to
land, across books whose pools have different shapes - not one book stepped
through three levels. Two points cannot show a curve's shape, and those two
were the endpoints. The same-day rank ladder makes the identical point on a
different axis: -2.5, +2.5, +12.4, +16.7 reads as monotonic only because the
intermediate rungs exist, and from its endpoints alone would look like a
threshold.

The earlier finding is unchanged and still governs WHERE to spend it: the gain
concentrates on weak datasets (r=-0.598), buying +0.10 there against +0.01 on
datasets that were already good.

Five books were skipped for having no tight arm to place a middle between.
Seed 20260905 only, six lines per gate.

**AND 100 CHOSEN CLIPS BEAT 200 — on similarity AND on how the output sounds,
2026-09-05, 51 books carrying all three arms.** Every arm until now held
exactly 200 clips, so SIZE and SELECTION had never been separated. The `half`
arm is the top 100 by tightness: half the data, chosen twice as strictly.

| arm | clips | ECAPA |
|---|---:|---:|
| control | 200 | 0.5368 |
| middle | 200 | 0.5584 |
| tight | 200 | 0.5920 |
| **half** | **100** | **0.6221** |

    control -> tight   +0.0551   35/51   p = 0.00023
    control -> half    +0.0852   44/51   p < 0.000001
    tight   -> half    +0.0301   36/51   p = 0.00032

**Selection does not merely substitute for data; it beats twice the data.**
Halving the training set while tightening the cut is worth +0.030 over the
200-clip tight arm on its own.

**The generated audio agrees**, which is a different question and the first
measurement this project has against goal 2.6. `generated_audio_quality.json`
scores the clips each adapter PRODUCED during its identity gate - 1,293 wavs
that were a by-product nobody had looked at - with DNSMOS and against the human
clip each was paired with:

    ovrl_mos        middle -> half   +0.0714   42/49   p < 0.000001
                    half -> tight    -0.0733    3/49   p < 0.000001
    duration_ratio  middle -> half   +0.0161   34/49   p = 0.028
                    half -> tight    -0.0245   16/49   p = 0.005

ECAPA asks whether the voice resembles the target. DNSMOS asks whether the
output is good speech at all, and both peak at the same arm.

**AND IT IS NOT BECAUSE THE CLIPS ARE CLEANER.** `half` differs from `tight`
in two ways - slightly tighter (0.9224 against 0.9176) and half the size - so
the obvious worry is that it simply holds better audio. Scoring the TRAINING
clips of all four arms with DNSMOS separates them (`arm_audio_statistics_
fourarm.json`, 54 books, 20 clips per arm):

| step | training-clip DNSMOS | adapter ECAPA |
|---|---|---|
| control -> middle | +0.0109 (p=0.021) | +0.0216 |
| middle -> tight | +0.0243 (p=0.00002) | +0.0336 |
| **tight -> half** | **-0.0016 (p=0.74, null)** | **+0.0301 (p=0.00032)** |

**The training audio of `half` and `tight` is indistinguishable in quality -
3.3732 against 3.3748, 29 of 54, p=0.74 - and one of them produces a markedly
better adapter.** Silence fraction says the same: 0.2684 against 0.2672,
p=0.70. So for the step that matters, quality is flat while the outcome moves,
and audio quality cannot be the mechanism.

That leaves size. `half` is `tight`'s own top 100 by the same ranking, so the
selection rule is held fixed and the training sets differ in how many clips
they contain. **Fewer clips, better adapter, and not because the clips are
cleaner.**

This does not undo the confound recorded above for the LOWER steps: from
control to tight, quality and tightness rise together and remain entangled.
The dissociation is specific to the step where size changes.

**Run health.** 53 of 59 gates, 10 failures. Six books have no half arm. Four
of the failures left zero-byte training logs in a burst of six seconds
immediately after a gate released the card - the signature of VRAM not yet
freed when the next process claimed it, and the reason `project.py` carries
worker-stepdown retries that a chain calling `train_lora.py` directly does not
get. They cost nothing to redo: the chain skips by artifact.

Seed 20260905 only, six lines per gate; per-book numbers are noisy and the
aggregate carries this.

Seed 20260905 only. Six lines per gate, so per-book numbers are noisy and the
aggregate is what carries this.

**BUT THE TIGHT CLIPS ARE ALSO THE CLEANER RECORDINGS — measured 2026-09-05,
58 books.** A speaker embedding is computed from audio, and audio that is
quiet, clipped, noisy or half silence embeds oddly for reasons that have
nothing to do with WHOSE voice it is. So selecting near a dataset's centroid
may be selecting clean recordings rather than a consistent voice, and the two
imply different tools. Paired within book, 40 clips per arm:

| feature | control | tight | wins | p |
|---|---:|---:|---:|---:|
| snr_db | 63.87 | 64.66 | 32/58 | 0.351 |
| silence_frac | 0.2987 | **0.2704** | **5/58** | **<0.0001** |
| spectral_flat | 0.3207 | **0.3079** | **7/58** | **<0.0001** |
| rms_db | -24.02 | **-23.76** | **43/58** | 0.0002 |
| rms_var | 0.0641 | 0.0626 | **11/58** | **<0.0001** |

Tight clips are systematically louder, less silent, less noise-like and more
level-stable - four of five features at p<=0.0002, three near-unanimous across
books.

**This does not overturn the selection result**, which is measured on held-out
audio and stands. **It undermines the stated mechanism.** "The dataset is more
nearly one voice" is no longer the only reading: selection works, and which
lever it pulls is not established.

**DNSMOS AGREES, so the six statistics above were measuring something real.**
They are hand-rolled, which is precisely the unchecked instrument this project
has been burned by, so they were checked against the published no-reference
model Emilia-Pipe filters on - installed for this, and not written here. Same
58 books, 20 clips per arm:

| DNSMOS | control | tight | wins | p |
|---|---:|---:|---:|---:|
| ovrl_mos | 3.3251 | **3.3728** | **53/58** | <0.0001 |
| sig_mos | 3.5860 | **3.6210** | **50/58** | <0.0001 |
| bak_mos | 4.0806 | **4.1117** | **52/58** | <0.0001 |

All three dimensions favour the tight arm at p<0.0001. The decision rule was
fixed before the numbers arrived: agreement validates the six statistics,
disagreement would have withdrawn the conclusion drawn from them.

**`bak_mos` is the telling one.** Background quality is a property of the
RECORDING, not of whose voice is on it, and the tight arms have cleaner
backgrounds in 52 of 58 books. That is the confound in its purest form.

**But the standard filter would not act here.** OVRL sits at 3.33 and 3.37,
both above Emilia-Pipe's >=3.0 cutoff, so a DNSMOS filter at the conventional
threshold would reject almost nothing in this corpus. Quality is a real
confound in these arms without being a usable lever at that setting, and the
quality-selection arm therefore needs a RELATIVE cut - top 200 by DNSMOS -
rather than the absolute one.

**The six statistics are signal measures, not perceptual quality.** They score
nothing on their own. It asks only whether
the arms differ systematically on measurable properties of the signal, which is
what makes quality a confound. SNR is the single null and is also the crudest
of the five (a loud/quiet percentile ratio, not a speech/noise separation), so
its silence carries little.

**The decisive follow-up is selection on quality ALONE** - top 200 by a
cleanliness score, ignoring the centroid. If that matches the tight arm, the
lever was quality and the tool should be a perceptual filter rather than an
embedding centroid. Emilia-Pipe keeps 29.4% of raw audio at DNSMOS >= 3.0;
this pipeline filters nothing perceptual at any point.

**Evidence** — `arm_audio_statistics.json`, `arm_audio_statistics_dnsmos.json`, `tight_gate__<dataset>_s20260905__{control,tight}.json`,
`dataset_tone_spread.json`, and
`app/tests/test_dataset_tone_spread.py`, which validates the statistic on
synthetic embeddings whose structure is known: one cluster scores above 0.9,
two score lower, and the value falls monotonically at 1, 2, 4 and 8 clusters,
so the number can be read as *how much of a mixture is this*. A single clip
returns no statistic rather than a perfect 1.0.

**A second instrument agrees with the mixture diagnosis and does not improve
on it (2026-09-13).** Two audiobook-TTS papers prune character speech before
training by prosody alone: Chalamandaris et al. (LREC 2014) by Mahalanobis
distance in (F0 mean, F0 std), Piits et al. (LREC 2022) naming lower HNR,
steeper spectral slope and larger loudness swings as what separates a
narrator's character speech from narration. `dataset_prosodic_spread.py`
measured those on 40 seeded clips from every shipped dataset (74 scored):

| feature | r vs ECAPA fidelity | partial r, controlling tone-spread tightness |
|---|---:|---:|
| across-clip F0 spread | −0.37 (p=0.001) | +0.08 |
| between/within F0 ratio | −0.39 (p=6e-4) | −0.05 |
| alpha-ratio spread | −0.43 (p=1e-4) | −0.14 |
| F0 outliers beyond 2 SD | −0.19 | −0.25 (p=0.03) |

The five REBUILD datasets carry 2.6× the across-clip pitch spread of working
ones (44.6 vs 17.1 Hz, Mann–Whitney p=0.02, n=5/59), so the papers' signature
is present. But once the ECAPA tightness above (r=0.58) is held fixed, every
prosodic feature falls to |r|≤0.25: they measure the same mixture, more
coarsely. Not adopted as a detector. The papers' remaining claim — that
*removing* the outlying clips and retraining gives a better voice, which the
audit never tried — is `run_chains/prune_retrain_20260913.sh`
(`prune_prosodic_clips.py`, both rules, one REBUILD adapter, paired against
a fresh retrain on the original data). Prediction: it helps a prosodic
mixture and not a two-person one.

**Evidence** — `dataset_prosodic_spread.json`.

**Pruning, run the same night: a modest cleaner for the middling datasets,
not a repair for the broken ones.** Each of the five REBUILD datasets was
retrained twice from the original clips (the library recipe, no seed) and
once from the pruned clips, all scored by `library_voice_fidelity` on the
same 20 val lines:

| adapter | shipped | retrain 1 | retrain 2 | pruned |
|---|---:|---:|---:|---:|
| breathy_alto_50s_f_fantasy | 0.398 | 0.294 | 0.333 | 0.388 |
| silky_baritone_30s_m | 0.501 | 0.306 | 0.339 | 0.403 |
| warm_alto_50s_f_gothic | 0.604 | 0.627 | 0.598 | 0.593 |
| husky_baritone_20s_m_supernatural | 0.160 | 0.149 | 0.116 | 0.075 |
| silky_baritone_45s_m | 0.103 | 0.081 | 0.078 | 0.086 |

The two control draws agree within 0.04 everywhere, so training variance is
small. Pruning lifts the two mid-range datasets by 0.06–0.10 over both
draws — the prosodic-mixture case the prediction named — and does nothing or
harm on the three at or below 0.16, which the audit already called
different-people mixtures. Chalamandaris' rule is therefore a cleaner, not a
repair; the re-diarize verdict stands.

**A second finding fell out of the controls.** The shipped adapters for the
two mid-range datasets score 0.10–0.20 above BOTH fresh retrains on the same
zips (0.398 vs 0.29/0.33; 0.501 vs 0.31/0.34), with the other three equal.
Two agreeing retrains rule out noise: something about how those two were
originally trained differs from today's `batch_train_lora` defaults. Not
diagnosed; compare their per-adapter training_meta.json before retraining any library
voice "to the same settings".

**Evidence** — `prune_retrain__<adapter>__fidelity.json` (control + pruned)
and `prune_retrain__<adapter>__control_rep2_fidelity.json` for the five.

**The gap is not the garble floor (2026-09-14).** One candidate cause was
`train_lora.GARBLE_FLOOR = 4.1`: in target-loss mode the trainer discards
any epoch whose loss falls below 4.1, and the shipped adapters' recorded
losses (4.095, 4.022) sit exactly there, so today's retrains may be keeping
a worse epoch than the originals did. Tested by retraining both mid-range
datasets for a fixed 4 epochs with no floor and no target, twice (grad-accum
8: losses 4.51/4.46; grad-accum 4, the library setting: 4.16/4.10), scored
the same way: ECAPA **0.335/0.337** and **0.315/0.319** — inside the
0.29–0.34 band of the two floored retrains, nowhere near the shipped
0.398/0.501. Keeping the overshoot epoch does not recover the shipped level,
so the floor stays as it is and the cause is still in the original runs'
settings. Evidence — `floor_test__nofloor_4ep__fidelity.json`,
`floor_test__nofloor_4ep_ga4__fidelity.json`.

**Character speech vs narration as training data: not the lever, and the
sign depends on the reader (2026-09-13).** Piits et al. (LREC 2022) found a
same-speaker character-speech corpus trained the worst-rated voice with
three synthesisers; LibriQuote (Findings ACL 2026) argues character
quotations are the expressive data TTS lacks. `run_chains/libriquote_{4992,2033}_20260913.sh`
trained one adapter on a LibriVox reader's quotations and one on the same
reader's matched narration (eval-set recipe, 200 clips each), and scored
both on the held-out book's quotes AND narration:

| ECAPA vs the human clip | reader 4992: quotes → | narration → | reader 2033: quotes → | narration → |
|---|---:|---:|---:|---:|
| quotes-trained adapter | 0.465 | 0.515 | **0.630** | **0.637** |
| narration-trained adapter | **0.527** | **0.603** | 0.583 | 0.603 |

Narration wins both columns for one reader, quotes win both for the other;
F0 correlation is 0.67–0.74 in every cell, so neither corpus buys
expressivity. The n=1 conclusion from the afternoon ("train on narration")
did not survive its own replication, which is the reason the second reader
was queued. What the two share: the two adapters sit within ~0.1 of each
other and both below the clone arm, so filtering character lines out of a
narrator's dataset is not how the tone-mixture problem gets fixed either.
Both LibriQuote corpora are CC BY-NC 4.0: evidence only.

**Evidence** — `libriquote_{4992,2033}_{quotes,narration}_adapter_on_{quotes,narration}_score.json`.

One trap for anyone re-running this audit: the retrained adapters record
`num_samples` while the older ones record `sample_count`. Two field names for
one concept - checking only one of them silently reports the wrong count, which
happened on the first pass of this audit.

**Nine seeds at full 75-adapter coverage, 2026-09-01–04, and the estimate has
CONVERGED.** Seeds 20260916–20260924 at `lines=20`, each scoring 74 of 75
adapters (the 75th, `warm_baritone_40s_m_gothic`, records `no val clips` on
every run — an honest recorded gap in that dataset, not a harness failure).
Each figure below is the mean across adapters of that adapter's median, then
averaged over the nine seeds:

| metric | mean | sd across seeds | running-mean drift, last 4 seeds |
|---|---:|---:|---:|
| ECAPA | 0.5917 | 0.0024 | **0.0006** |
| `vtl_ratio` | 0.9910 | 0.0028 | 0.0009 |
| `f0_median_ratio` | 1.0714 | 0.0069 | 0.0020 |
| `f0_spread_ratio` | 1.1473 | 0.0142 | 0.0038 |
| `dur_ratio` | 0.9989 | 0.0190 | 0.0063 |

**Stop adding seeds.** A tenth moves pooled ECAPA by under 0.001, which is two
orders of magnitude below the differences this metric is used to decide.

**The tenth seed was predicted before it landed, and it CONFIRMED the claim.**
Seed 20260925 was still running when the paragraph above was written, so it is
a check on the convergence claim rather than an input to it:

| metric | 9 seeds | 10 seeds | moved | seed 20260925 alone |
|---|---:|---:|---:|---:|
| ECAPA | 0.5917 | 0.5915 | **0.0001** | 0.5903 |
| `f0_median_ratio` | 1.0714 | 1.0722 | 0.0008 | 1.0791 |
| `f0_spread_ratio` | 1.1473 | 1.1472 | 0.0002 | 1.1455 |
| `vtl_ratio` | 0.9910 | 0.9910 | 0.0000 | 0.9913 |
| `dur_ratio` | 0.9989 | 0.9989 | 0.0000 | 0.9990 |

Every pooled figure moved by 0.0008 or less. Note that a single seed still
wanders — 20260925's own `f0_median_ratio` is 1.0791 against a pooled 1.0722 —
which is the reason to quote the pooled number and the spread rather than any
one draw.

**The finding is not the ECAPA number, it is the two pitch ratios.** Duration
is essentially exact and vocal-tract length is within 1%, but the library
speaks **7% high in median pitch** and with **15% wider pitch spread** than the
narrators it imitates. That is stable to ±0.007 across nine independent draws,
so it is a property of the library, not of a sample — and it is consistent with
2.5, which found pitch RANGE the axis that separates a convincing voice from a
close one.

**What it does NOT say, and this is the whole reason the next run exists.**
These are ratios against a human narrator with **no null to read them
against**. Nothing here separates "the adapter sings 7% high" from "any
synthetic voice sits 7% above this narrator" — a stock voice never asked to
match anyone would also produce a ratio, and nobody has measured what it is.
Reading 1.07 as an adapter defect is an inference, not the measurement
([[Rule 19]]).

`--control-voice` adds that arm: the same narrators, the same clips, the same
metrics, the engine's default stock voice in place of each LoRA, and the same
seed, so the arms differ in the voice alone. Until it reports, the honest
statement is that the library's pitch ratios are precisely measured and their
cause is unattributed.

Evidence: the nine `ab_test_runtime/experiments/library_fidelity_seed_*_n20_full75.json`,
`app/tests/test_library_fidelity_control_arm.py`.

**Target — train on `train/` only; 0 adapters trained on their own val split.**

Until then, every per-adapter fidelity number in the library is an **upper
bound**: it is measured on material the model has heard. It can still rank
adapters, because all are contaminated identically — a voice that scores badly
on its own training data is genuinely bad.

**Twenty clean retrains promoted 2026-08-15.** All 26 candidates that cleared
the retraining summary were independently regenerated and identity-gated on
six held-out lines. Twenty passed the 0.45 gate and beat the weights currently
shipped, so they were installed with receipt and rollback backup
`ab_test_runtime/promotion_backups/20260815_152050.json`; five passed identity but did not beat
the current library and one failed identity at 0.393. Exact-source hash checks
confirmed every installed adapter matches the path recorded by its gate.

The live manifest now reports **21 of 75 adapters still trained on 200 clips**,
with 46 on the clean 180-clip split and eight at other sample counts. Seven
2026-08-08 promotions already contained clean 180-sample weights but retained
stale 200-sample manifest counts; reconciling those counts removed the apparent
disagreement with each adapter's training_meta.json (one per adapter
directory, 177 on this machine and none committed - so it is a description of
where to look, not a citation anyone else can follow). The goal
remains **OPEN**, but deployment—not merely retraining evidence—has removed
contamination from 20 shipped voices.

**Nineteen more clean retrains promoted 2026-08-15.** The first decontamination
run paired copied medoid audio with the first sample's unrelated transcript at
inference time. Repairing that metadata changed 52 candidates; all 40 remaining
candidates were then independently regenerated on six held-out lines. Thirty-
two passed the ≥0.45 identity floor and 19 also beat the shipped weights, so
only those 19 were installed. Seven failed identity and 14 passed identity but
did not beat the shipped voice; all 21 were left untouched. Receipt and rollback
backup: `ab_test_runtime/promotion_backups/20260815_175016.json`.

#### The reference clip is CAUSAL — established by intervention, not correlation

> **What this is.** Before training a voice, the pipeline picks one recording
> to define "who this speaker is". Every one of the 200 training samples is
> anchored to that single file. This measures what happens when it is the
> wrong person.
>
> **Why it matters.** It was chosen as "whatever clip happens to be first",
> with no check. When that clip belonged to someone else — which happens when
> the automatic speaker-splitting misfires — the whole voice was built on the
> wrong identity, and nothing reported a problem.

**Metric** — adapter speaker-similarity when only the reference clip changes.
**Probe** — `app/experiments/reference_intervention.py`.
**Current** — 2026-08-07. Same 180 training clips, same seed, same epochs;
**only the reference file differs**:

| reference | adapter |
|---|---|
| medoid (most representative clip) | **0.695** |
| least-typical clip of the same narrator | 0.634 |
| **a different narrator entirely** | **0.154** |

**A wrong-speaker reference costs 0.541.** That drops a working voice into
exactly the range the broken library adapters occupied (0.004–0.14), which is
enough to explain all of them.

The fine-grained contrast transfers almost perfectly: a **0.058** change in
reference quality produced a **0.061** change in the adapter — **transfer ratio
1.06**. Small reference differences matter proportionally; large ones are
catastrophic.

**This supersedes the correlational finding below.** The +0.76 correlation was
consistent with a third cause — a messy dataset yielding both a bad reference
and a hard learning problem. The intervention rules that out: nothing varied
except one file.

**It also explains the "training lottery" that never existed.** Retrained
adapters recovered from 0.027 to 0.685 on apparently identical settings. The
extracted dataset zips carry no `ref.wav`, so `train_lora.py` fell back to its
*first training clip* — a different, usually better reference. The recovery was
a reference change all along. Three runs at a fixed seed give 0.739 / 0.736 /
0.685, so training itself is deterministic and **a retry loop would be
useless**.

#### The correlational evidence that led here

`train_lora.py` extracts the speaker embedding from ONE reference clip and uses
it for all 200 training samples, so a single wrong file sets the voice identity
regardless of how clean the training audio is.

Swept across all 75 adapters on 2026-08-07 (`ref_clip_match.py`):

- **correlation(reference matches its narrator, adapter quality) = +0.59**
- **7 adapters have a reference that is not their own narrator** (<0.3)
- **4 of those 7 also failed** as adapters

+0.59 is a real effect and not a complete explanation. The clearest cases are
stark — `husky_baritone_20s_m_anime` has a reference scoring **−0.026** against
its own training data and an adapter at 0.027 — but `warm_tenor_20s_m` reaches
0.725 with a reference at 0.096. A mismatched reference does not doom an
adapter, and a good adapter does not prove a good reference.

**What this changes:** for those 4, "retrain" is the wrong prescription. The
*reference clip* needs fixing first, which is cheaper than either retraining or
rebuilding the dataset.

**Retraining the seven with a corrected reference**, measured on held-out clips:

| adapter | shipped | retrained |
|---|---|---|
| husky_baritone_20s_m_anime | 0.004 | **0.691** |
| warm_baritone_40s_m_fantasy | 0.062 | **0.694** |
| warm_tenor_20s_m | 0.090 | 0.411 |
| velvety_mezzo_30s_f_gothic | 0.084 | 0.187 |
| silky_baritone_45s_m | 0.079 | 0.088 |
| husky_baritone_40s_m_military | 0.141 | 0.149 |
| warm_baritone_50s_m_gothic | 0.544 | 0.468 |

Two dead voices became good ones. The three that barely moved are the ones
whose DATASETS are mixed-speaker (2.7 above): there the reference was never the
binding constraint, and rebuilding is still required.

**EVERY CLIP ALREADY CARRIES THE BOOK'S OWN WORDS — 2026-09-04.** Character
identity is currently recovered by clustering speaker embeddings, which is why
a cast production splits correctly while one narrator performing many
characters collapses into a single tone-mixed dataset. The proposed fix was to
locate each clip in the book's text so it could inherit the speaker its line
was annotated with. **That work is unnecessary: the alignment already exists.**

    7 titles, 1,400 clips     located 1,399     word-for-word exact 1,385 (98.9%)
    decoy (unrelated novel)   0.5%
    order agreement           Spearman rho = 1.000, p = 0

The original pipeline force-aligned the audiobook against the ebook and stored
the book's prose, not a transcript. **The 100% match rate is therefore
circular** — it confirms where the text came from rather than discovering an
alignment, and `exact_word_for_word` is the number that carries the finding.
Labelling a clip with its character is a join on text, not a fuzzy match or an
audio problem.

The decoy earns its place: without it, "100% of clips match the book" is
equally consistent with a matcher that matches any English prose, and 0.5% on
an unrelated novel is what makes the specificity a measurement rather than an
assertion. It holds across English fantasy and Japanese light novels in
translation (local_series_104, local_reading_003, local_reading_004, A local_book_g_pair of Dragons, local_book_c, local_book_b, local_book_a).

**Twenty titles have both an EPUB and audiobook clips**, so this is not a
one-book curiosity. The 29 annotated scripts are all local_title_001 and overlap none
of the 51 audiobooks, which is why the roster cannot be used directly today —
the books would need annotating first, and attribution runs at 71–89% (1.1,
1.3), so the labels would be imperfect rather than gold.

**What the field does that this pipeline does not.** Emilia-Pipe filters
in-the-wild speech on *intra-clip x-vector variance for speaker consistency* —
the same statistic as 2.7's tightness measure, used as a **filter** rather than
a score — plus DNSMOS >= 3.0 and cross-ASR consistency, retaining **29.4%** of
raw audio. This pipeline applies no perceptual quality filter at any point:
the only file mentioning DNSMOS or UTMOS is `app/experiments/robotic_proxy.py`,
an experiment outside the dataset path. Selecting the 200 clips nearest a
volume's dominant mode, rather than 200 arbitrary ones, is the cheapest form of
that idea and needs no new model.

**THE LIBRARY'S SCORES WERE OPTIMISTIC, NOT PESSIMISTIC — 2026-09-06.** Every
figure this goal rests on came from each adapter's own dataset val split, drawn
before the same-voice guard existed. Re-gating all 75 on voice-verified clips
measured **68; the other 7 were refused** for pools too small to verify, which
is the correct outcome and not a gap:

    library median   0.6235          below 0.45:  8
    voice-filtered   0.5857          below 0.45: 10
    mean delta      -0.0412   fell 54 of 68   Wilcoxon p < 1e-5

One voice recovered — `husky_baritone_20s_m_supernatural` 0.160 -> 0.509 — and
four the library called healthy fell below the gate, `warm_tenor_20s_m` worst
at 0.657 -> 0.349.

**THE CLEAN MEASUREMENT, ALL 75 ON CLIP-VERIFIED HOLDOUTS — 2026-09-06.** The
library was re-gated a third time, now with the clip-level guard (#489), the
short-holdout refusal (#493) and `--oversample 5`. **66 measured, 9 refused** —
each refusal a book too contaminated to yield 12 verified clips, where the old
scheme's answer was a number.

    library median   0.6235  ->  guarded  0.6004
    mean delta       -0.0149      median  -0.0270
    fell             46/66        Wilcoxon p = 0.0035
    below 0.45        7  ->  6
    moved < 0.15     61 of 66

**The library was mildly optimistic and nothing worse.** The drop is real and
significant, and it is about one and a half points; **61 of 66 adapters move
less than 0.15**. The ranking was broadly right. Only the absolute numbers were
flattered by scoring against clips chosen before the same-voice guard existed,
and the 0.45 gate should be read against these figures rather than the
library's.

**"More adapters are broken than we thought" is withdrawn for good.** 7 -> 6.
That claim has now failed at every stage of this investigation - on the
contaminated re-gate, on the clean 48, on the clean 40, on the nine rebuilds,
and here on the full clean set. It should not be retested.

**The two largest movers go UP**, and that is the finding with consequences:

| adapter | library | guarded |
|---|---|---|
| `husky_baritone_20s_m_supernatural` | 0.160 | **0.527** |
| `warm_baritone_40s_m_1` | 0.338 | **0.670** |
| `husky_baritone_40s_m_military` | 0.618 | 0.210 |
| `warm_tenor_20s_m` | 0.657 | 0.349 |

Two voices the library called dead are healthy once measured against the right
person. **The library's failures were more often measurement artifacts than
broken voices**, which is exactly why rebuilding them came out a null with a
downside: three of the nine rebuilt adapters were never broken.

**THE TONE-SPREAD CORRELATION DOES NOT SURVIVE THE CLEAN SET.** This run
existed to settle it, and the answer is that it shrinks every time the
measurement improves:

| scored against | r | p | n |
|---|---|---|---|
| library val splits (contaminated) | +0.584 | 4.8e-08 | 74 |
| first re-gate, volume guard only | +0.526 | 4.1e-06 | 68 |
| its uncontaminated subset | +0.662 | 3.3e-06 | 40 |
| **clip-verified, all 66** | **+0.253** | **0.040** | 66 |
| weaker half alone | +0.185 | 0.30 | 33 |
| stronger half alone | +0.035 | 0.85 | 33 |

At p=0.040 among the day's many comparisons, with **neither half significant
alone**, this is not established. **"Tightness is a screen, not a dial" is
withdrawn** - that framing came from the +0.526 and +0.662 readings, and on
properly guarded holdouts the screen is not there either. Dataset tone spread
should not be used to reject a dataset before training.

**The pattern across the whole thread.** Four claims from this line of work
have now been withdrawn - the failure count, the r=-0.843 baseline dependence,
both rebuild rescues, and now the tone-spread correlation - and every one
shrank in the same direction as the instrument got cleaner. See
[[agreement_is_not_validation]]. What survived is smaller and duller than what
was claimed: the library is slightly optimistic, and rebuilding does not help.

**Evidence** — `guarded_regate__<adapter>.json` (66).

**HALF OF THAT IS THE INSTRUMENT, AND THE FAILURE-COUNT CLAIM DOES NOT SURVIVE
— investigated 2026-09-06.** Two supposedly clean holdouts disagreed by 0.42 on
one adapter, which turned out to be two defects compounding:

- **`build_unseen_holdout` guards at VOLUME level.** It keeps a volume whose
  centroid is >= 0.85 similar to the trained one, but a volume of a multi-voice
  book contains every character in it. `crisp_mezzo_30s_f` is char2 of a
  two-voice book, and **7 of its 20 held-out clips are the other character**
  (anchor cosine 0.05-0.16 against a real clip of the trained voice, versus
  0.59-0.86 for the rest).
- **`library_voice_fidelity.extract_val` reads `entries[:limit]`** - the first
  12 clips in FILE ORDER, not a sample. All seven foreign clips sit in that
  window.

Over all 20 clips the two holdouts barely differ (median 0.638 against 0.732).
The 0.42 gap is the read window, not the data. **A verdict that depends on the
order lines were written to a file is not a measurement.**

Contamination is NOT general - 5 of 6 sampled holdouts hold zero foreign clips
- but it is structurally scoped: **20 of the 68 are char2-or-higher**, where the
volume-level guard cannot separate characters, and those fell nearly three
times as hard as the rest (-0.0746 against -0.0272).

Restricted to the **48 adapters from one-voice books**, both central claims
hold, and one does not:

| claim | all 68 | clean 48 |
|---|---|---|
| median | 0.6235 -> 0.5857 | 0.6393 -> 0.6084 |
| mean delta | -0.0412, p<1e-5 | **-0.0272, 38/48, p=1e-6** |
| tone-spread correlation | r=+0.526 | **r=+0.538**, p=8e-5 |
| below 0.45 | 8 -> 10 | **3 -> 3** |

So the library WAS optimistic and the correlation IS real, both on
uncontaminated data. **But "the count of broken adapters went up" was an
artifact** of the char2+ group and is withdrawn: on one-voice books the count
does not move at all. Every char2-or-higher figure in this goal should be read
as provisional until the guard filters clips rather than volumes.

This is the first internally consistent measurement of the library for the 48;
one procedure, and a refusal rather than a guess for the 7 unverifiable pools.

`dataset_tone_spread`'s correlation survives the correction and keeps its
shape. Recomputed against the 68 corrected scores:

| population | r | p | n |
|---|---|---|---|
| as published (library scores) | +0.584 | 4.8e-08 | 74 |
| voice-filtered scores | **+0.526** | 4.1e-06 | 68 |
| weaker half only | +0.480 | 0.004 | 34 |
| stronger half only | +0.184 | 0.30 | 34 |

**Tightness is a screen, not a dial.** It discriminates strongly among broken
adapters and is indistinguishable from noise among working ones. Use it to
reject a dataset before spending five minutes training it; do not expect it to
improve a voice that already passes.

**REBUILDING DOES NOT HELP. THE WHOLE RESULT BELOW WAS CONTAMINATION —
re-measured 2026-09-06.** Nine adapters were rebuilt with the tight arm and
gated against their shipped versions. Scored on the ORIGINAL
`build_tight_dataset` val splits that produced this section's first version,
the pooled result was a null (mean +0.053, p = 0.65) carrying a strong
structure inside it, `r = -0.843, p = 0.0043` between gain and shipped
baseline, which appeared to replicate the `r = -0.598` measured over 54 books.

Those val splits were never checked for voice. They are **22.2% a different
person**, worse than the re-gate holdouts' 10.7%, with 8 of 9 affected — and
`husky_baritone_20s_m_supernatural`'s was **17 of 20 foreign, median anchor
cosine 0.006**, which is the adapter this section used as its example of a
working voice being damaged. Both of its numbers were measured against someone
else.

Re-run on holdouts built with the clip-level guard, one voice by construction,
both arms on the same fresh clips:

| adapter | old ship | old rebuilt | new ship | new rebuilt | delta |
|---|---|---|---|---|---|
| `breathy_alto_50s_f_fantasy` | 0.291 | 0.277 | 0.367 | 0.384 | +0.017 |
| `breathy_mezzo_20s_f_scifi` | 0.547 | 0.475 | 0.559 | 0.510 | -0.049 |
| `breathy_tenor_18s_m_supernatural` | 0.492 | 0.517 | 0.449 | 0.539 | +0.090 |
| `crisp_mezzo_30s_f` | 0.552 | 0.554 | 0.533 | 0.504 | -0.029 |
| `husky_baritone_20s_m_supernatural` | 0.548 | 0.413 | 0.527 | 0.509 | -0.017 |
| `velvety_mezzo_30s_f_gothic` | 0.057 | 0.363 | 0.150 | 0.059 | -0.091 |
| `warm_alto_40s_f_1` | 0.388 | 0.520 | 0.437 | 0.534 | +0.097 |
| `warm_baritone_40s_m_1` | 0.171 | 0.475 | **0.670** | **0.355** | **-0.316** |
| `warm_tenor_20s_m` | 0.395 | 0.322 | 0.349 | 0.344 | -0.005 |

| | mean | rose | Wilcoxon | r(gain, baseline) |
|---|---|---|---|---|
| contaminated holdouts | +0.0529 | 5/9 | p = 0.65 | **-0.843**, p = 0.0043 |
| voice-guarded holdouts | **-0.0337** | 3/9 | p = 0.50 | **-0.368**, p = 0.33 |

**Three claims are withdrawn.**

- **"Gain depends on baseline" is withdrawn.** `r = -0.843` becomes `-0.368,
  p = 0.33`. It had replicated a prior `r = -0.598`, and that agreement proved
  nothing: both measurements shared the defect. Two results agreeing is not
  evidence when they share an instrument.
- **Both rescues are withdrawn.** `warm_baritone_40s_m_1` read 0.171 -> 0.475
  and actually reads **0.670 -> 0.355**: the shipped adapter was healthy and
  rebuilding BROKE it, a swing of -0.316 in the opposite direction to the one
  recorded. `velvety_mezzo_30s_f_gothic`'s +0.306 becomes -0.091, and at 0.150
  shipped it remains broken.
- **The operational rule "rebuild below ~0.30, leave above 0.45 alone" is
  withdrawn**, because the population it was drawn from was mislabelled: two of
  the three "genuinely broken" adapters were not broken.

**What survives is a null with a downside.** Mean **-0.0337**, 3 of 9 rose,
p = 0.50, and four adapters at or above 0.45 came out worse than they went in.
Tight-selection rebuilding is not a rescue tool.

**THE HALF ARM RESULT INHERITS THIS AND IS NOW UNINTERPRETABLE.** It compared
100 clips against 200 on `velvety_mezzo_30s_f_gothic`, `warm_baritone_40s_m_1`
and `breathy_alto_50s_f_fantasy`, chosen because they were "genuinely broken",
scored on the same contaminated splits. Half beat tight on all three
(+0.039, +0.018, +0.051, mean +0.0359 against +0.0301 over 51 books) and that
number is not withdrawn — nothing has re-measured it — but its premise is:
`warm_baritone_40s_m_1` was never broken. **The comparison must be re-run on
guarded holdouts before it is cited.**

Its leak check remains sound and is worth keeping: keyed on
`(source_volume, text)`, after a first version that compared basenames and
**could never have fired**, because every split renumbers from zero and one
clip present in two splits carries two different names. It reported CLEAN on a
file compared against itself. It now passes three cases with known answers —
train/val CLEAN, val/val LEAK 20 of 20, control-train/val CLEAN.

**Evidence** — `guarded__<adapter>__{shipped,rebuilt}.json` (18).

**What this cost, as a lesson.** Every claim withdrawn here was a correct
number with a wrong instrument behind it, and each was believed because
something agreed with it: the r replicated an earlier r, the rescues were large
and consistent, the damage example was dramatic. [[Rule 21]] says validate the
instrument before trusting the readings; the sharper form is that AGREEMENT
BETWEEN TWO RESULTS IS NOT VALIDATION when both rest on the same unchecked
measurement.

**Evidence** — `regate_vf__<adapter>.json` (68),
`rebuild_newexp__<adapter>__{shipped,rebuilt}.json` (8),
`half_rescue__<adapter>__half.json` (3), and
`tight_rebuild__<adapter>__{shipped,rebuilt}.json` for the first five.


**Evidence** — `text_audio_alignment_pilot.json`.

---

### 2.9 Pitch-carried meaning survives synthesis

> **What this is.** In Japanese and Chinese, pitch is not decoration. 箸
> (chopsticks) and 橋 (bridge) are both *hashi* and differ only in where the
> pitch falls; a Chinese syllable spoken on the wrong tone is a different
> word.
>
> **Why it matters, and why nothing else here can see it.** A wrong accent
> transcribes back to identical characters, so CER reports success. Speaker
> similarity (2.1) is an embedding distance and is blind to it. The listener
> this project has speaks English, and for these two languages can honestly
> report only that something "sounds off". This is the axis that failure hides
> in.
>
> **Why this is reachable.** Both intended pitches are recoverable without a
> human: OpenJTalk returns the accent nucleus of any Japanese sentence, and
> pypinyin returns the tone of every Chinese syllable. Verified on the
> minimal pair — 箸 comes back accent 1, 橋 accent 2.

**Metric** — two, kept separate on purpose. Against a human reading the same
line: f0 correlation in semitones after DTW, and Gross Pitch Error. Without a
reference: agreement between the produced f0 and the accent or tone the text
says it should have.
**Probe** — `app/experiments/prosody_fidelity.py` (reference-based),
`app/experiments/expected_prosody.py` (reference-free).
**Current** — reference-based, 40 lines per arm, 2026-08-17:

| language | arm | f0 correlation | GPE |
|---|---|---|---|
| Japanese | clone | 0.728 | 0.146 |
| Japanese | lora | 0.721 | 0.177 |
| Chinese | lora | 0.747 | 0.190 |
| Chinese | clone | 0.730 | 0.165 |
| English | clone | 0.403 | 0.471 |
| English | lora | 0.282 | 0.475 |

The fused measure — produced f0 against the *expected* accent, which is the
one that works without a matching human recording — has both an aligned
Japanese baseline (2026-09-19) and a contextual Mandarin baseline (2026-08-23),
below. The equal-time baseline is historical; neither aligned comparison
replaces fluent-listener calibration.

**Expectation extraction expanded to every available line, 2026-08-22.** The
reference-free half now runs on all 150 Japanese and all 150 Chinese evaluation
lines (`expected_prosody__ja_n150.json` and
`expected_prosody__zh_n150.json`). Japanese output records accent phrases,
mora counts and accent nuclei; Chinese output records syllable tone sequences
and neutral tones. This establishes the expected labels at useful scale. It
does **not** establish the fused baseline: generated-audio f0 has still not
been aligned to those mora/syllable labels, so the status and no-target policy
above remain unchanged.

**First fused baseline, 2026-08-23.** `expected_prosody_fusion.py` compared
the generated voiced contour with the text-derived accent/tone template on all
150 lines per language. Japanese direction agreement was **53.2%** with mean
correlation **0.085**; Mandarin was **51.6%** and **0.066**
(`expected_prosody_fusion__{ja,zh}_n150.json`). This is effectively chance and
falsifies equal-time placement as a useful evaluator. The artifact identifies
that limitation explicitly: morae/syllables were distributed across voiced
time rather than forced-aligned. The next baseline must align linguistic units;
no quality threshold should be set around these coarse numbers.

**Context-conditioned Mandarin baseline advances, 2026-08-23.** A Chinese
XLSR-53 CTC model aligned AISHELL-3 characters to 150 held human readings;
five-bin, speaker-centred F0 contours were learned from the first 100 lines and
evaluated on the untouched 50 (`contextual_mandarin_tone_generated_n150.json`).
Conditioning each tone on its left and right tone raised held-human mean contour
correlation from **0.2545 to 0.3939** across 622 scored units, so the online
coarticulation hypothesis survives local data. Against the same human-trained
expectation, clone scored **0.3947** over 655 units and LoRA **0.4188** over 676:
both reach the held-human ceiling on this triage measure. This does not establish
a listener-calibrated quality threshold or close 2.9, but it replaces the
falsified equal-time Mandarin template with a viable contextual baseline and
provides no evidence that either current Mandarin arm is deficient.

**Perceptual calibration package prepared, 2026-08-23.** `Japanese Accent
Calibration.html` in Downloads contains eight independently shuffled matched
human/clone/LoRA sentences. It asks pronunciation correctness, Japanese pitch-
accent naturalness, and overall delivery as separate questions, with an explicit
`cannot tell` option for the two language-specific judgements. The concealed arm
mapping is `japanese_accent_calibration_key.json`. This prepares the listener
calibration called for above but supplies no rating evidence until a Japanese
speaker completes it; non-speakers can validly rate delivery only.

**The aligned Japanese baseline, 2026-09-19.** `aligned_japanese_accent.py`
gives every mora a start and end from a CTC forced alignment (torchaudio's
MMS aligner; pyopenjtalk's romanised phones are its vocabulary, so no kana
normalisation) and reads f0 inside that interval, on all 150 Kokoro lines
per arm — 4,074 morae, 94–95% voiced, no line skipped. Three scores are
kept apart: the H→L **drop** after the accent nucleus (the cue that
separates 箸 from 橋), the initial **rise** of a phrase whose nucleus is not
mora 1, and the **correlation** of the whole H/L template with the mora
medians. Unaccented phrases (427 of 1,082 — OpenJTalk writes heiban with the
nucleus on the last mora, which inside the phrase is indistinguishable from
odaka) never enter the drop score.
(`aligned_japanese_accent__n150.json`; hand-checked on three lines before
the run — morae 60–140 ms in text order, the 、 pause left out of every
vowel — and the 箸が / 橋が / 端が minimal set pinned in
`test_aligned_japanese_accent.py`.)

| arm | drop realised (accented phrases) | initial rise | template correlation |
|---|---:|---:|---:|
| **human** (the ceiling) | **72.6%** of 606 | 63.5% of 666 | 0.353 (790 phrases) |
| clone | 74.4% of 614 | 68.7% of 671 | 0.370 (799) |
| LoRA | 71.2% of 597 | 66.3% of 643 | 0.347 (765) |

**The instrument discriminates**: the human reader realises the drop on 73%
of accented phrases against a 50% chance line, and the template correlation
is 0.35 where the equal-time baseline above reported 0.085. By nucleus
position the human reader is at 82.3% when the nucleus is after the first
mora and 59.9% when it is the first mora (atamadaka, n=262) — mora 1 is also
the pitch onset, so a first-mora fall is the hardest case for the measure,
not for the reader. **Both synthetic arms sit within two points of the human
on every score**, clone slightly above and LoRA slightly below — the same
ordering the reference-based f0 correlation gave (0.742 / 0.717). On these
150 lines Japanese pitch accent survives synthesis at about the human rate.
The Chinese half keeps its own contextual baseline above; this does not
replace it. No target is set from a first run.

**No target yet, deliberately.** The aligned Japanese and contextual Mandarin
measurements above exist. A listener-calibrated quality threshold does not.
The next task is fluent Japanese/Chinese assessment of the existing listening
packages and calibration of these measures against those judgments, not
another first fused baseline. No threshold is inferred from the first runs.

**Two things already worth carrying forward.** The Japanese and Chinese arms
disagree about which method wins — clone leads on Japanese pitch accent, LoRA
on Chinese tone — so "the clone beats the LoRA" should not be quoted as
language-independent; it was established on ECAPA, which cannot see either.
And English agrees with its reference far worse than either CJK language,
which is either a real weakness of that arm or an artifact of that eval set,
and n=40 cannot yet separate the two.

**Re-run at n=150 on 2026-08-20** — every line the three sources have, nearly
four times the sample, CPU only since the probe scores clips already on disk
(`prosody_fidelity_{en,ja,zh}_n150.json`):

| | f0 correlation n=40 → n=150 | GPE n=40 → n=150 |
|---|---|---|
| English LoRA | 0.2815 → **0.2889** | 0.4749 → 0.4729 |
| English clone | 0.4032 → **0.3428** | 0.4711 → 0.4721 |
| Japanese LoRA | 0.7211 → 0.7173 | 0.1769 → 0.1882 |
| Japanese clone | 0.7284 → 0.7418 | 0.1459 → 0.1456 |
| Chinese LoRA | 0.7472 → 0.7293 | 0.1898 → 0.1975 |
| Chinese clone | 0.7296 → 0.7277 | 0.1648 → 0.1776 |

**Two things it does settle.** The English deficit is not a small-sample fluke:
0.29-0.34 correlation against 0.72-0.74 for both CJK languages, and roughly
three times the gross pitch error, stable across a fourfold change in n. And
the arm difference is much smaller than n=40 suggested - English clone-over-
LoRA halved from 0.12 to 0.054, Chinese went from 0.018 apart to 0.002, and
Japanese stayed inside 0.025. **The arms are close; the languages are not.**

**What it does NOT settle, and cannot.** The question above is whether English
is weak because of the ARM or because of the EVAL SET, and more draws from the
same LJSpeech recordings cannot tell those apart - both predict the same score
at any n. Only a second English reference set can. (When this paragraph was
written it said none existed and nobody had queued the job. Both halves were
wrong: eight private narrators had been scored on 2026-08-20/24 and never
written up, and a public reader was added on 2026-09-13. Both follow.)

**Two more English sets, 2026-09-13.** Same instrument throughout
(`prosody_fidelity.py`, f0 correlation in semitones after DTW, GPE), the LoRA
arm trained by the recipe in `RECIPES.md`.

| English set | holdout | arm | n | f0 corr median / mean | GPE mean |
|---|---|---|---:|---|---:|
| LJSpeech — public, F, non-fiction | whole works | LoRA | 150 | 0.308 / 0.289 | 0.473 |
| | | clone | 150 | 0.374 / 0.343 | 0.472 |
| **Hi-Fi TTS reader 9017 — public, M, fiction** (Dumas) | whole works | LoRA | 143 | **0.346 / 0.263** | 0.558 |
| | | clone | 149 | **0.337 / 0.278** | 0.496 |
| eight private narrators, 20 lines each (`second_english_eval_20260820`) | val split *inside the one book the adapter trained on* | LoRA | 159 | 0.457 / 0.437 | 0.400 (median) |
| | | clone | 159 | 0.520 / 0.450 | 0.329 (median) |

Per private narrator the LoRA median runs 0.28–0.63 and the clone 0.02–0.69
(`prosody_second_english__*.json`); the private transcripts are ASR output
from the preparer, the public ones are human.

Hi-Fi 9017 is the LJSpeech design on a different reader: `hifitts_fetch.py`
pulls one reader from the CC BY 4.0 parquet mirror, `ljspeech_prepare.py`
holds out two whole works (`antoinetteromances4`, `celebratedcrimesv1`, both
separate LibriVox projects from the D'Artagnan volumes it trains on),
`ljspeech_build.py` resamples both sides to 24 kHz, and the ceiling/floor
anchors come from `ljspeech_score.py`: ECAPA LoRA 0.555, clone 0.646,
human-vs-human 0.751 (LJSpeech: 0.690 / 0.757 / 0.833) — the ceiling bounds
both arms, as 6.1 requires.

**What the numbers say, kept apart from what they measure:**

- **A second public reader reads like the first.** Opposite sex, fiction
  rather than non-fiction, human transcripts, held-out works: both arms land
  within a few points of LJSpeech on f0 correlation. Two public English sets
  agree; the English deficit against Japanese (0.72, also a whole-novel
  holdout — `kokoro_generate.json`) is not an LJSpeech artifact.
- **The private set is the outlier, ~0.15 higher on both arms.** Measured,
  not explained. The hypothesis that separates it from the public sets is
  the split: those held-out lines come from the same audiobook, session and
  recording chain as the training clips, which is the leak the split-by-work
  design exists to prevent, and same-session material predicts exactly a
  higher correlation. It was tested the same day, as far as the data allows
  — see the next bullet — and until the rest is tested the eight-narrator
  figure must not be quoted as "English prosody is fine on our own voices".
- **One narrator re-split by time, 2026-09-13: adjacency is part of it, not
  all of it.** The private datasets' val split is clip-level random:
  `val/sample_1600` ends at 14684.9 s of the audiobook and
  `train/sample_1601` starts at 14684.9 s — neighbouring sentences of one
  paragraph on opposite sides. `library_time_split.py` re-split
  `warm_baritone_30s_m_1` by time: train on the earliest 150 clips
  (244.6–267.5 min of the book), a 293 s gap, val the last 20 (272.4–275.5
  min); library recipe, seed 1234, stop gate 1.0x
  (`run_chains/private_narrator_time_split_20260913.sh`).

  | split, same narrator | LoRA f0 corr median / mean | clone median / mean |
  |---|---|---|
  | random clips, neighbours across the split (08-20) | 0.600 / 0.543 | 0.690 / 0.605 |
  | time-ordered, 293 s gap | **0.519 / 0.458** | **0.517 / 0.582** |
  | the two public sets | 0.26–0.31 | 0.28–0.34 |

  Removing adjacency cost 0.08 (LoRA) and 0.17 (clone) on the medians and
  less on the means, and the narrator still sits 0.15–0.2 above both public
  sets. So adjacency explains part of the private premium; what remains is
  either the session (the zip covers 31 minutes of one recording, so the gap
  can be no wider) or genuinely better prosody on the narrator's own
  material, and only a different chapter of the same book could separate
  those. n = 20 lines, one narrator, one seed.
- **Arm order flips between sets and is small everywhere.** LoRA over clone
  by 0.009 on Hi-Fi, clone over LoRA by 0.066 on LJSpeech and 0.063 on the
  private set (medians). With per-set spreads this wide the arm is not the
  variable that matters for English prosody; the language is.
- **The 2.3 gate paid for itself.** The first Hi-Fi adapter was trained at
  lr 5e-6 — copied from `ljspeech_eval/adapter/training_meta.json`, the
  runaway adapter, whose metadata is indistinguishable from the working
  `adapter_lr1e6` — and produced 163.8 s of audio for every held-out line,
  merged and unmerged alike. Retrained at 1e-6 it passes the stop gate at
  1.1x. `RECIPES.md` and `test_recipes.py` exist because of that morning.

Evidence: `ab_test_runtime/experiments/time_split__warm_baritone_30s_m_1_generate.json`,
`prosody_time_split__warm_baritone_30s_m_1.json`, `app/experiments/library_time_split.py`;
`ab_test_runtime/experiments/hifitts_9017_generate.json`,
`prosody_hifitts_9017.json`, `hifitts_9017_score.json`,
`prosody_second_english__*.json` (eight files), `second_english__*_generate.json`;
`run_chains/hifitts_9017_20260913.sh`; corpus provenance in
`ab_test_runtime/corpora/PROVENANCE.md`.

---

## 3. Reliability — does a run finish and produce the right thing



## 4. Speed and cost

### 4.1 Faster than real time

**Metric** — generation seconds ÷ audio seconds. LOWER is better.
**Target — median ≤ 0.90x, worst case ≤ 1.50x.**

**Current — OPEN.** The current bf16 LoRA path does not meet the target:
the bounded 2026-11-05 native-Windows ROCm run measured median 2.2745x
generation/audio time, versus 1.2713x for its merged control (+78.9%). Neither
arm meets the median target. Real multi-voice throughput remains unverified.
This goal belongs in Part I; historical “MET” entries are not its current verdict.

**Open — demoted from met on 2026-09-04.** The goal recorded median
0.91x / 0.98x / 0.97x, slowest 1.21x, and called itself "MET, barely". That
figure does not say which VOICE PATH produced it, and the paths differ by half
again. Measured the same day on the same RX 9070 XT, from the raw seconds in
the TTS logs:

| path | clips | median | worst | verdict |
|---|---|---|---|---|
| **LoRA voices** | 4,251 | **1.23x** | 1.38x | **MISSES** the 0.90x target |
| stock voice | 1,417 | 0.83x | 0.96x | meets it |

**The LoRA path is what the product ships.** Multi-voice audiobooks assign a
LoRA per character, so the arm that misses is the arm in use, and it misses by
37%. It is also slower than the 1.21x this goal recorded as its WORST case,
across 4,251 consecutive clips rather than 300.

**The cost is the adapter, not the card.** Same machine, same day, same
validation clips, differing only in whether a LoRA is applied: 1.23x against
0.83x. Applying an adapter costs about **50% more generation time**, and
nothing here had recorded that.

**A trap worth naming, because it inverts the answer.** `tts.py` logs
`17.9s -> 14.5s audio (0.81x real-time)` — that is audio ÷ generation, where
HIGHER is better. This goal measures generation ÷ audio, where LOWER is
better. Read one as the other and a 1.23x failure reads as a 0.81x pass.
`generation_realtime_rate.py` parses the raw seconds and reports only this
goal's convention.

**What would close it** is either a faster LoRA path or an explicit decision
that 1.23x is acceptable for multi-voice work — a target change is a legitimate
outcome, but it has to be made rather than inherited from a measurement that
did not separate the paths.

Evidence: `ab_test_runtime/experiments/generation_realtime_rate.json`,
`app/experiments/generation_realtime_rate.py`.

**The adapter cost is the unmerged forward pass, and merging removes it —
2026-09-12.** `tts._init_local_lora` wraps the talker in
`PeftModel.from_pretrained` and leaves it there, so every decoder step
computes `W·x + B·A·x` for every targeted module. `peft`'s `merge_and_unload`
folds `B·A` into `W` once. Same engine, same adapter
(`breathy_alto_50s_f_fantasy`), same seed, same six lines, three arms in one
process on the RX 9070 XT — `app/experiments/lora_merge_speed_probe.py`:

| arm | n | median | worst | best |
|---|---:|---:|---:|---:|
| LoRA unmerged (as shipped) | 6 | **1.250x** | 1.272x | 1.226x |
| LoRA merged | 6 | **0.835x** | 0.844x | 0.828x |
| stock voice, no adapter | 6 | 0.928x | 1.005x | 0.828x |

The merge itself took 0.03 s. Merged, the adapter path runs at the stock
model's speed and inside this goal's target on both the median and the worst
case; unmerged it reproduces the 1.23x measured over 4,251 clips above, so
the six lines are standing in for the production figure rather than
contradicting it. A second, one-line run sixteen minutes later
(`lora_merge_speed_probe__9070xt-20260912-fixed.json`) reads 1.241x / 0.826x / 0.821x. n = 6 on one adapter: the *ordering* and the
size of the gap are what this measures; the third decimal is not.

What this does not yet show: that the merged model's audio is the same. The
probe keeps every wav (`lora_merge_speed_probe__9070xt-20260912_wavs/`, not
committed) and they have not been compared. `merge_and_unload` is
mathematically the same forward pass in exact arithmetic; in bfloat16 it is
not guaranteed to be bit-identical, and the engine already reloads the base
model whenever the adapter changes, so a merged talker cannot be un-merged
without that reload. Closing this goal is a change to `tts.py` plus a
listening or waveform check on the merged output, not this probe. It is not
in this entry.

Evidence: `ab_test_runtime/experiments/lora_merge_speed_probe__9070xt-20260912.json`
(six lines),
`lora_merge_speed_probe__9070xt-20260912-fixed.json` (one line), `app/experiments/lora_merge_speed_probe.py`.

**Current serving update — 2026-11-05 (#1710).** bf16 serving now retains
the unmerged PEFT wrapper with fp32 adapters; fp32 serving still merges.
[Bounded native-Windows ROCm batch-one evidence](fork-adoption-evidence/1710/rocm-20261105/README.md)
finds lower adapter-induced logit error but 64.3% higher median per-line wall
time and 78.9% higher median generation/audio time than bf16 merge on six
texts/two seeds. The serving switch is dtype-wide, including CUDA and Linux
ROCm, but only one native-Windows RX 9070 XT was measured; there is no serving
mode opt-out. CUDA, Linux ROCm and multi-voice throughput are unqualified.
Unmerged recovery certificates/window-cache reuse are unavailable; new bf16
LoRA renders produce audition-only take history, with guarded Restore unavailable.
Evaluation evidence v3 predates this serving change and must be rerun as v4;
old artifacts are retained, not silently relabelled. Version 4 still binds
configured device settings, not resolved dtype/serving mode: CPU/fp32 merged
evaluation can validate for GPU/bf16 unmerged serving under `device: auto`.
Cross-device/mode evaluation currency remains unresolved. #1710 stays open.
The following entries are historical merged-path results.

**The merge is shipped; the goal stays open until re-measured — 2026-09-12.**
At that historical revision, `tts._init_local_lora` called `merge_and_unload`
and served the plain talker. The then-current regression rejected unmerged
serving; `app/tests/test_lora_merge_into_talker.py` now distinguishes retained
bf16 adapters from fp32 merging. The audio check the previous entry
asked for, on the probe's kept wavs: each arm reproduces itself bit-for-bit
(sample correlation 1.000 warm-up vs run), and merged vs unmerged is a
different waveform — sample correlation ≈ 0, envelope correlation 0.82,
identical duration on all six lines — so bf16 rounding of the merged weights
changes the token path. ECAPA speaker similarity, six lines: merged vs
unmerged on the same line **0.714** (min 0.508), the unmerged adapter against
itself across different lines 0.538, the adapter against the stock voice
0.057. The merged render is the same voice, differing from the unmerged one
by less than the adapter differs from itself line to line. What closes the
goal is `generation_realtime_rate.py` over a real multi-voice run on the
merged path, not six lines.

**Re-measured from real renders since the merge, 2026-09-29: the target reads as met on
single-adapter renders; the multi-voice run is still to do.** `generation_realtime_rate.py` over the three TTS logs written after the merge
shipped whose generations are all LoRA-path, on the RX 9070 XT (each log names the card): the
2026-09-12 merged library-fidelity run (n = 479), the 2026-09-28 goal-2.7 retrain evaluation
(n = 597) and the 2026-09-28 run after goal 4.2 (n = 122). **Median 0.83x / 0.83x / 0.82x, worst
0.88x / 0.98x / 0.90x**, against the target of 0.90x and 1.50x, and against the 1.23x median and
1.38x worst measured unmerged over 4,251 clips above. Artifact:
`ab_test_runtime/experiments/generation_realtime_rate__postmerge-20260929.json`. **What this does
not show:** these are single-adapter fidelity and retrain evaluations, not the real multi-voice
run the entry above says closes the goal, so it does not stand in for that run; and
the logs record only the `TTS [local lora]` tag, not whether the talker was merged, so that the
merged path served the 2026-09-28 runs is inferred from the merge being shipped behaviour since
2026-09-12. A fourth log (the hifitts_9017 generate log, 2026-09-13) mixes clone and LoRA
generations, which the script does not separate, so it is left out.

---

### 4.2 Local should not need the cloud

> **What this is.** Keeping the version that runs on your own machine roughly as
> good as the version that rents a much larger computer.
>
> **Why it matters.** Cloud runs cost money per hour and send your book to
> someone else's computer. If local is nearly as good, that is a real choice
> rather than a compromise — and the app has no dependency it cannot survive
> losing.
>
> **Why this is reachable.** It is already true: local is at 97–99% of cloud on
> all four books. This goal exists to *defend* a property already held, because
> properties like this are usually lost by accident rather than by decision.

**Metric** — best local accuracy ÷ best cloud accuracy, per book.
**Current** — 97.2% / 98.7% / 97.5% / 99.0% against the llama-3.3-70b
ceiling of 2026-08. **Re-measured 2026-09-18 against the new cloud ceiling
and OPEN on two books:** DeepSeek v4-pro with the `michel2_full` prompt is
now the best cloud arm (96.9 / 90.9 / 97.0 / 95.7 per book, best of its
thinking-off and thinking-low cells), and the best local arm per book
(Qwen3.8-27B michel2 94.3 / 88.6, Qwen3.8 michel2_full 91.7, A3B michel2_full
88.9) gives **97.3% / 97.5% / 94.5% / 92.9%** — local_series_0016 and
local_series_053 fall outside the 5% band. Both sides moved up by ten points
or more; the gap opened because the cloud model gained more on the two
hardest books than a 16–22 GB local file did. The local figures are bases
with no adapter; the michel2-shape adapters for Qwen3.8 and A3B (RECIPES,
"Attribution adapters") are the work on this goal. Evidence —
`lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-{off,low-8k}-michel2_full-20260917.json`,
`lora_serving_eval__qwen38-27b-q4km-michel2{,_full}-tnr0-*-20260917.json`,
`lora_serving_eval__qwen36-35b-a3b-thinking-michel2_full-tnr0-*-20260917.json`.

**The adapters' contribution, measured 2026-09-20.** Per book, the best
local arm with an adapter does not move the ratio: the Qwen3.8 adapter's
gains land at Q3_K_XL and IQ2_XXS (+1.3, +2.6), rungs below the best local
file, and at Q4_K_M it is 0 with reasoning on; the A3B adapter's only gain is
IQ1_M reasoning-off (+3.0), also below the best rung. So the two open books
stay open at 94.5% / 92.9%, and what the adapters bought is a lower floor:
Qwen3.8 IQ2_XXS (7.3 GB) with its adapter reaches 85.7, the number the base
needs 13.1 GB for. RECIPES §"The same ladder with the michel2-shape
rights-clean adapters"; evidence as in 1.3's entry of the same date.

**On all 28 PDNC novels, 2026-09-28 — 19 of 28 within 5%.** Against DeepSeek v4-pro on
the goal-1.3 instrument (the same 336 windows for both), the best local base, Qwen3.8-27B
UD-Q3_K_XL, holds local/cloud ≥ 0.95 on **19 of 28** books; A3B IQ1_M on 11. The misses
concentrate on the same books for both: Hard Times (76 vs 94), Where Angels Fear to Tread
(85 vs 98), Winnie-the-Pooh (85 vs 96), A Room with a View (88 vs 99). Base models, no
adapter; 12 windows a book, so a single book's figure is a sample, not a verdict. Still
OPEN; the work is now nine named books rather than two.

**Target — hold local within 5% of cloud on every book.**

## 5. Text handling


### 5.2 Names pronounced consistently

> **What this is.** A dictionary telling the voice engine how to say unusual
> character names, so a name sounds the same on page 1 and page 300.
>
> **Why it matters.** Inconsistent pronunciation of a main character's name is
> the kind of flaw a listener cannot stop noticing once they have noticed it.
>
> **Why this is reachable, and the trap already avoided.** The machinery is
> built and tested; the dictionary just ships empty. Two traps were handled in
> advance. First, capitalisation matters: in one book "Felt" is a character and
> "felt" is an ordinary verb, appearing 242 and 65 times, and respelling the
> name must not touch the verb. Second, nicknames record *identity*, not
> *sound* — the app knows "Betty" is "Beatrice", but saying "Beatrice" aloud
> where the book wrote "Betty" would put a word in the audio that is not in the
> book. That is worse than mispronouncing it.

**Metric** — character names spoken the same way across a book.
**Probe** — `app/pronunciation.py`, `pronunciation.json`.
**Current, checked 2026-10-10** — infrastructure exists; the committed lexicon
has 42 name entries and **0 active replacements** (all values are empty).
The existing listening packages below await ratings before any replacement
is selected. **BASELINE TAKEN 2026-08-08** (`name_consistency.py`, 48 saved books):

| | |
|---|---|
| character names appearing in prose | 454 |
| spelled more than one way, beyond capitalisation | **23 (5.07%)** |
| of those, covered by the pronunciation lexicon | **0** |
| lexicon entries in total | 5 |

The dominant pattern is deliberate authorial syllabification — `Subaru` 1068
times against `Su-ba-ru` once, a stylistic stretch the engine will voice as
three separate syllables. Rare per book, but each instance is audible, and the
lexicon covers none of them.

**Capitalisation is excluded and that mattered.** Counting it gave 5x more
hits, all false: a character named Felt collides with every sentence-initial
"Felt", and the engine pronounces those identically. Only variation surviving
case-folding — an accent, a hyphen, a different letter — is counted.

**Measured on the prose, not the speaker labels.** The first version of this
counted variant `speaker` values and found 0 of 777, because those are
upper-cased and canonicalised upstream and cannot vary. That was a protected
surface, the same mistake as auditing TTS input rather than output (5.1).

#### WHEN a respelling is applied matters more than which one

The lexicon still ships empty, so nothing below changes the current number. It
changes the rule the lexicon has to follow when it is filled, and that rule was
not obvious. Measured 2026-08-19/20 over 1,582 terms with at least five book
appearances, paired, on the shipped hyphen form and on the same form with the
separator removed (`respelling_hyphen_allrows_n1600.json`,
`respelling_none_allrows_n1600.json`, scored by `respelling_selectivity.py`):

| | rescues where the plain reading FAILS | breaks where it already WORKS |
|---|---|---|
| hyphen (shipped) | 199 / 1306 = **15.2%** (CI 13.3–17.3) | 193 / 277 = **69.7%** (CI 63.9–75.0) |
| no separator | 131 / 1281 = **10.2%** (CI 8.6–12.0) | 219 / 301 = **72.8%** (CI 67.4–77.7) |

**Both forms break roughly seven of every ten words the engine was already
saying correctly.** Applied to every term the shipped form nets **+6 words**
(199 wins, 193 losses, p=0.80 — indistinguishable from doing nothing) and the
separator-free form nets **−88** (p=2.96e-06, actively harmful). Applied only
where the plain reading fails, the shipped form nets **+199** and can cost
nothing, because those words were not being said anyway.

So a respelling should be a **conditional**, not a substitution: apply it to a
term only when the plain rendering has been shown to fail on that term. That is
a property of the *policy*, not of the derivation table, and it is the same
finding either separator gives.

#### The recogniser and the ear disagree about the separator, and both are right

Removing the separator removes the pauses. Measured over 119 terms in all three
forms (`respelling_pauses_separators_3arm.json`), internal pause time against
the un-respelled control: `none` 43/74 discordant, **p=0.20 — indistinguishable
from ordinary speech**; `space` 87/107, p=3.8e-11; `dot` 115/118, p=1.65e-30.

A blinded listener rating nine terms (`earcheck_separator_results.json`) chose
the two pause-free forms in **8 of 9** words and the most-chopped form in
**none** — dot 0/9, p=0.075; plain-or-none 8/9, p=0.020.

But the separator is doing real work. Paired on the same 1,582 terms, the
hyphen rescues **167** of the words the plain reading fails against the
separator-free form's **98** (p=1.46e-06) — the pauses are part of what makes
the syllables individually recoverable. **The recogniser prefers the hyphen and
the ear rejects it.** That is a product trade-off between intelligibility and
naturalness, not a measurement to be resolved, and it should be decided
deliberately rather than by whichever instrument was run last.

**Target — a populated lexicon for the shipped demo book, and 0 substitutions
that alter a non-name word.**

**Owner earcheck prepared, 2026-08-23.** Existing measured takes for `kansai`
and `otsuka` are packaged as four shuffled forms with the mapping in a separate
concealed key (`kansai_otsuka_listening_{package,key}.json`; rendered to
Downloads as `Kansai Otsuka Pronunciation Test.html`). No entry is promoted
until the owner rates it; preparing a test is not evidence that a form is
correct.

---

### 5.4 Transcription and clip boundaries in the preparer

> **What this is.** Before any voice can be trained, an audiobook has to be
> transcribed and cut into clips. This measures how well that first step works.
>
> **Why it matters.** It is upstream of everything in section 2. A clip cut
> 30 ms early loses a consonant off *every* training sample; one cut 300 ms
> late drags in a word from the next line. Neither shows up as an error — it
> shows up later as a voice that never quite sounds right, with no way to trace
> the cause. Getting the words wrong is the more obvious failure and the less
> damaging one.
>
> **Why boundaries decide the choice.** Word accuracy is easy to compare and
> tempting to rank on. But the preparer needs the audio *sliced*, so a backend
> that hears perfectly and cannot place a boundary is useless to it.

**Additional scored evidence, 2026-09-30.** Japanese large-v3 scoring is
complete for 180 generated and 90 human recordings: grouped CER is
13.14%/12.32% at two seeds, with separate-arm means spanning 13.21–15.43%.
Matching grouped human CER is 27.01%; reference lengths differ, so these
are descriptive comparisons, not significance or native-pronunciation
approval. Chinese human controls average 43.15% CER. These controls retain
recognizer/source-transcript uncertainty rather than treating ASR as a
perfect judge. See [completed score replay](docs/results/thunder-japanese-development-2026-09-30.md).

Five historical boundary audits were recounted on CPU: 93/1,000 sampled
chunks alert (per-source 4.5–14.0%). These are saved ASR/source edge
conflicts, not manually confirmed cut errors or new alignment measurements.
They do not close the Japanese boundary goal. See [historical comparison](docs/results/thunder-historical-comparison-2026-09-30.md).

**Private text-reading check, 2026-10-10.** Measured on a local set that is
not in the repo; source material and detailed results remain private. This
text-only check does not establish audio, ASR, speech-onset, pitch-accent,
pacing or native-listener quality. Use the existing audio and listening
packages for the remaining fluent-listener and onset-definition work before
sourcing or generating more material. No target or goal status changes.

**Metric** — WER (CER for CJK) against human transcripts, plus alignment error
against known boundaries.
**Probe** — `app/experiments/asr_backends.py`. The alignment probe concatenates
clips with 0.5 s gaps, making file-start positions arithmetic. Those positions
are not necessarily speech onsets: the 2026-09-28 lead-in audit in
[Measurement integrity](#6-measurement-integrity) found quiet before the first
word. Before judging the boundary target, hand-mark the existing 50 onsets or
adopt and validate one onset definition for truth and scoring alike. This
measurement ambiguity is not evidence that the alignment target is met.
**Current** — 50 clips per language, 2026-08-06:

| lang | backend | WER/CER | align median | within 300 ms |
|---|---|---|---|---|
| EN | whisper.cpp base | 3.0% | **80 ms** | **90%** |
| EN | whisper.cpp large-v3 | **1.8%** | 45 ms | 80% |
| EN | SenseVoice | 3.8% | 10158 ms | 20% |
| ZH | whisper.cpp base | 44.3% | **84 ms** | **100%** |
| ZH | whisper.cpp large-v3 | 14.1% | 826 ms | 20% |
| ZH | SenseVoice | **11.3%** | 17957 ms | 10% |

**MET for English and Chinese. OPEN for Japanese — the n=10 result did not
survive confirmation at n=50, 2026-08-16.**

**Japanese: Silero windowing fixes the segmentation, 2026-08-16.** The
diagnosis below — that both whisper.cpp checkpoints fail to segment Japanese
— was correct about those checkpoints and wrong as a dead end. Putting a
Silero VAD in front of whisper.cpp finds the boundaries the checkpoints miss
(`asr_silero_whisper_ja_offset20.json`, held-out rows 20–29):

| JA arm | CER | align median | within 300 ms | segments |
|---|---|---|---|---|
| whisper.cpp base alone | — | — | — | 5/10 found |
| **silero + whisper.cpp** | **7.67%** | **39 ms** | **90%** | 14 predicted / 10 scored |

Against the target below that is CER 7.67% ≤ 20% and alignment 39 ms ≤ 150 ms
— both clear, with the best alignment median of any language. The probe scores
character-level for Japanese (`asr_backends` auto-detects CJK from the
reference), so the 7.67% is a CER despite the artifact's `wer_mean` key.

**Confirmation at n=50 refuted it, 2026-08-16.** Since 5.4 measures
transcription and alignment rather than voice identity, it does not need the
same-speaker design the build inherits from the voice goals, so a 50-clip set
was cut from the four Japanese novels already on disk
(`kokoro_ja_asr_set.py`, `asr_silero_whisper_ja_confirmation.json`):

| reader | n | CER | align median | within 300 ms |
|---|---|---|---|---|
| kouyahijiri-by-kyoka-izumi | 13 | 24.6% | 347 ms | 38% |
| kusamakura-by-soseki-natsume | 13 | 26.2% | 243 ms | 69% |
| botchan-by-soseki-natsume-2 | 11 | 29.2% | 400 ms | 36% |
| gan-by-ogai-mori | 13 | 34.9% | 117 ms | 69% |
| **pooled** | **50** | **28.7%** | **272 ms** | **58%** |

Against CER ≤ 20% and alignment median ≤ 150 ms, the pooled result fails both
and **every reader fails on CER**. This is not one bad recording dragging a
mean: the spread is 24.6–34.9% with no reader near target, and
over-segmentation is uniform at 1.8–2.1× expected.

#### That table is the ORTHOGRAPHIC column, and the reading column already exists

Found 2026-08-20 by reading the artifacts rather than the summary. Every
figure above is `wer_mean` — character agreement on the written form. This
project decided long ago that the written form is the wrong thing to score
Japanese on: `asr_backends.to_reading` exists precisely so "scoring compares
sounds not script", and its own docstring records the reason — *CER 28.7%, CER
on readings 9.9%. Two thirds of the "error" was orthography.*

**The reading-space score for this very set was taken on 2026-08-19** —
three days *after* the confirmation above — and never reached this document:

| `asr_ja_readings.json`, n=50, same build | value |
|---|---|
| `wer_mean` (orthographic, the table above) | 0.2871 |
| **`cer_reading_mean`** | **0.0989** |
| `cer_reading_median` | 0.0733 |

Three further artifacts agree within a point: `asr_ja_cutting_control` 0.1006,
`asr_ja_largev3_readings` 0.1023, `asr_ja_trimmed` 0.0971.

**So the CER half of this target is met at 9.9% against ≤ 20%**, and the
sentence "every reader fails on CER" is reading the wrong column. It is exactly
the [[Rule 19]] failure the document warns about — the numbers were right, the
sentence around them was not — and it is the second time this artifact's
`wer_mean` key has misled a reader into treating a CER as a WER.

Two things this does **not** say, both stated so the correction is not
overtaken by its own enthusiasm:

- **Per-reader reading CER is now measured too, and every reader passes.**
  `asr_reading_rescore.py` recomputes it from the hypotheses `--keep-hypotheses`
  already stored — arithmetic on committed text, no audio, no model, no GPU.
  The written column reproduces the table above exactly, which is what confirms
  it is the same set:

  | reader | n | CER as written | **CER on readings** |
  |---|---|---|---|
  | botchan-by-soseki-natsume-2 | 11 | 0.2921 | **0.0630** |
  | gan-by-ogai-mori | 13 | 0.3486 | **0.1010** |
  | kouyahijiri-by-kyoka-izumi | 13 | 0.2465 | **0.1362** |
  | kusamakura-by-soseki-natsume | 13 | 0.2620 | **0.0899** |
  | **pooled** | **50** | **0.2871** | **0.0989** |

  The worst reader is 13.6% against a 20% target. So "every reader fails on
  CER" is not merely reading the wrong column — it is inverted: on the measure
  this project argues is the correct one, **every reader passes**.
- **pykakasi returns *a* reading, not *the* reading.** 明日 is アス or アシタ
  depending on context and the converter cannot hear which. That ambiguity adds
  error rather than removing it, so 9.9% is a conservative figure — but it is
  also the gap that ふりがなWhisper (audio-conditioned readings, 1.23% CER on
  JSUT) is built to close, if this measure ever needs to be tighter.

**Alignment is the half that genuinely still fails**, at 272 ms pooled against
≤ 150 ms, and nothing above changes it. This goal stays OPEN for Japanese —
for one reason now, not two.

**The kokoro novel is the outlier, not the rule.** Its 7.67% / 39 ms stands
against five other Japanese samples between 24.6% and 34.9%. A control on
8 dataset-cut clips of kouyahijiri — the original cutting pipeline, so no
tooling of ours involved — scored 29.0% CER, agreeing with our own 24.6% for
that reader and confirming the CER finding is not an artifact of how we cut
audio.

Alignment is the part still open, and **our cutting is not the cause**
(`asr_ja_cutting_control.json`, 2026-08-16). The dataset-cut sets score 39 ms
(n=10) and 86 ms (n=8) while our four cut sets score 117–400 ms, which looked
like a tooling difference. Cutting the dataset's **own eight utterance ids**
with our pipeline settles it — the only variable left is the cutting:

| same 8 utterances | CER | align median | within 300 ms | segments |
|---|---|---|---|---|
| dataset-cut | 29.0% | 86 ms | 100% | 15/8 |
| our cut | 28.5% | **86 ms** | **100%** | 15/8 |

Identical. So the spread is **which clips are in a set**, not how they were
made — and the per-reader figures agree, running 117 ms on gan to 400 ms on
botchan. Note also that 15 predicted segments against 8 expected did not hurt
alignment at all, so over-segmentation is not the mechanism either.

That leaves clip content: leading or trailing silence, or utterances the VAD
splits differently. The earlier attempt to test this compared different
utterances and could not have isolated the variable; this one does.

**What this costs.** Silero windowing does fix Japanese *segmentation* — the
boundaries are found where whisper.cpp alone found 5 of 10 — but finding
boundaries is not the same as placing them accurately or transcribing between
them, and only the first was demonstrated at n=10.

**The Chinese remedy does not transfer, 2026-08-16**
(`asr_ja_largev3_hybrid.json`). Chinese was solved by splitting the two jobs,
so the same split was tried on the 50-clip Japanese set:

| JA backend | CER | align median |
|---|---|---|
| silero + base | 28.7% | 272 ms |
| large-v3 alone | 27.9% | 542 ms |
| hybrid (base + large-v3) | 27.8% | 328 ms |

Chinese gained **30 points** from large-v3 (44.3% → 14.1%). Japanese gains
**0.8**. Three backends spanning a 20x difference in model size land within
one point of each other, which rules out model capacity as the cause and
means the remaining explanation is not in the ASR at all.

Two candidates remain, and the second would change what this goal should
measure rather than how well we meet it:

1. The reference transcripts do not closely match the audio. These are
   LibriVox recordings aligned to Aozora texts, and the alignment is the
   dataset's, not ours.
2. **The metric is wrong for Japanese.** Character error rate punishes
   orthographic variation that is not an error: a model writing わたし where
   the reference has 私 has transcribed the word correctly and scores it as
   total failure. Japanese is the one language here where CER without
   orthographic normalisation is known to mislead, and no arm has ever been
   scored with it.

**It was the ruler, 2026-08-16** (`asr_ja_readings.json`,
`asr_backends --score-readings`). Scoring the same 50 clips on kana readings
rather than characters — the same audio, the same model output, the same
model:

| | mean | median | vs ≤20% |
|---|---|---|---|
| CER as written | 28.7% | 26.2% | FAIL |
| **CER on readings** | **9.9%** | **7.3%** | **PASS** |

**Two thirds of the "error" was orthography.** Japanese prose mixes kanji and
kana by authorial preference; a model picks its own convention; and CER
charges it for disagreeing about spelling with a transcript that had no single
correct spelling to begin with. `私` and `わたし` are the same word, read
identically aloud, and scored as total failure against each other.

That also explains the n=10 result this goal opened with. 7.67% was never
unrepresentative audio — it was a transcript whose orthographic conventions
happened to match the model's, which is why the honest four-reader number
lands at 9.9% rather than anywhere near 28%.

**So the CER condition is met and the alignment condition is not.**
Alignment stays at 272 ms against a 150 ms target, unchanged by any of this,
and remains the one genuinely open axis: dataset-cut clips score 39 ms and
86 ms while our four cut sets score 117–400 ms, with the seek defect ruled
out. Japanese transcription was never the problem; Japanese *boundaries*
still are.

**The old number is kept, not replaced.** `cer_reading_mean` is reported
alongside CER so every arm measured before this stays comparable, and the
character score remains the right one for languages that are not written in
two scripts at once.

**Chinese is solved by splitting the two jobs** (`whisper_cpp_hybrid`, added
2026-08-08). base decides the boundaries, large-v3 transcribes inside each one,
and each model is used only for the axis it wins:

| ZH arm | CER | align median | within 300 ms | segments |
|---|---|---|---|---|
| base | 44.3% | **84 ms** | **100%** | 10/10 |
| large-v3 | **14.1%** | 826 ms | 20% | 11/10 |
| **hybrid** | **14.5%** | **84 ms** | **100%** | 10/10 |

CER ≤20%, median ≤150 ms, ≥80% within 300 ms — all three met. The 0.4-point
CER cost against large-v3 alone is the price of transcribing inside windows the
model did not choose, and it is small: large-v3's advantage does *not* depend
on picking its own boundaries, which was the stated way this idea could have
failed.

**Japanese does not benefit, and the reason is upstream of the hybrid.** Both
checkpoints already fail to segment Japanese — base finds 5 boundaries out of
10 (median 2833 ms), large-v3 also 5 (4463 ms). The hybrid takes base's
segmentation, so it inherits that failure exactly: 25.2% CER, 2833 ms, 10%
within tolerance. Better transcription cannot repair boundaries that were never
found, and no combination of these two checkpoints will fix Japanese. That
needs a different segmenter, not a different pairing.

A first language-independent energy-VAD arm was measured 2026-08-15 and failed:
it oversegmented internal pauses (23 segments for 10 clips), with **510 ms**
median boundary error and only **20%** within tolerance. A Silero neural-VAD arm
was then tuned on clips 1–10, checked on 11–20, and frozen before the untouched
21–30 holdout. With 400 ms minimum silence and 250 ms speech padding, that
holdout reached **39 ms median**, **226 ms p90**, and **90% within 300 ms**,
meeting the boundary target (`asr_silero_vad_ja_holdout.json`). It still emits
14 segments for 10 clips, so neural VAD solves boundary placement but production
cannot assume one VAD segment equals one utterance. Silero is not installed in
either configured environment; this result used an isolated temporary install
and does not claim the app dependency is ready.

The proposed timestamp-gap coalescer was checked on CPU on 2026-08-16 and is
not safe. On the frozen holdout, the four extra within-utterance splits have
0.2–0.4 s gaps, but genuine adjacent utterances also have gaps as small as
0.4 s after VAD padding. A threshold that removes all extra splits therefore
also merges real boundaries. Production integration needs a segmenter-to-ASR
windowing design that tolerates internal splits, followed by downstream
transcription validation; it must not guess from timestamp gaps alone.

**Text-aware grouping also rejected, 2026-08-23.** On the unchanged frozen
50-clip set, monotonic minimum-reading-CER assignment reduced 93 consecutive
Silero windows to exactly 50 transcript lines
(`japanese_text_boundary_n50.json`). It changed neither the boundary median
nor the tail: **272 ms median, 419 ms p90, 58% within 300 ms**. Grouping internal
splits was not the missing lever; the VAD start timestamps themselves remain
offset on this four-reader set. Production stays unchanged and the goal stays
OPEN.

**Known-text CTC alignment also rejected at its development gate, 2026-08-23.**
Torchaudio forced alignment with the Japanese XLSR-53 CTC model was run through
the serialized GPU wrapper on the first 10 frozen clips
(`ctc_japanese_boundary_n10.json`). It scored all 10, but produced **613 ms
median error, 739 ms p90, and only 30% within 300 ms**. That is substantially
worse than Silero's 272 ms pooled median, so the preregistered small gate failed
and no 50-item run was performed. Production stays unchanged. Generic
known-transcript CTC is not the missing lever with this acoustic model; a future
attempt needs a Japanese phoneme/mora aligner or direct onset calibration, not
more scale with the same XLSR alignment.

**A note on reproducing this.** The first run of the comparison omitted
`--build`, silently scored a different clip set, and produced base 58.0% /
large-v3 67.0% — which read as "the goal's table does not reproduce". It did
reproduce, exactly, once the same build was passed. Always pass
`--build ab_test_runtime/<corpus>_eval/build.json`.

**Target — CER ≤ 20% in every language, with alignment median ≤ 150 ms and
≥ 80% of boundaries within 300 ms.**

**The finding that shapes the choice: no single configuration wins both.**
`base` is the better aligner (84 ms, 100% in Chinese); `large-v3` is the better
transcriber (44.3% → 14.1% CER) and **ten times worse at boundaries**.
SenseVoice is the best Chinese transcriber of all and effectively cannot
segment — 1 of 10 boundaries, a 17-second median error.

Words and boundaries can come from different passes. The hybrid was measured
above: it met the Chinese pilot's targets but did not meet the Japanese
alignment target. For Japanese, the later 2026-09-28 lead-in audit changes the next
step: establish speech-onset truth before interpreting another alignment
comparison. The target remains unchanged; a repeated hybrid baseline alone
cannot resolve that ambiguity.

---

## 6. Measurement integrity



Goals about the instruments themselves. These earned their place by failing.

> **Why a whole section on this.** Every number above is only worth what the
> thing that produced it is worth. A broken ruler does not announce itself — it
> just quietly reports plausible numbers that are wrong, and those numbers get
> believed and acted on. Each goal here exists because a measurement was
> trusted that should not have been.

**ReadAlong forced alignment tried on this instrument, 2026-09-28 — does not close it.** The
preparer has the book text, so known-text alignment was the untried route: ReadAlong Studio
(SoundSwallower + G2P, readalongs 1.2.2) on the same 50 clips, same concatenation and scorer
(`asr_backends.build_alignment_probe` / `score_alignment`). It has no Japanese G2P (`jpn` is
refused), so it ran on the universal fallback `und`. It finds **50 of 50** sentences — exact
segmentation, where the whisper route predicts 93 segments for 50 clips — but places each start
**0.54 s early** (signed median −0.540 s: it gives the 0.5 s gap to the next sentence), so the
raw median is **552 ms**, worse than the 272 ms baseline, with 20% within 300 ms. Removing that
constant bias — a calibration fitted on these same clips, so a flattering upper bound — leaves
**157 ms**, still just above 150. Alignment stays OPEN. Artifact:
`asr_readalong_ja_confirmation.json`; probe `app/experiments/asr_readalong_ja.py` (needs
`readalongs` in its own environment, not `app/env`).

**Most of the 272 ms is the clips' own lead-in, not the aligner, 2026-09-28.** The
instrument scores each boundary against a clip's FILE start, and these 50 real audiobook
clips carry quiet before their first word: median **0.30 s** by Silero, **0.50 s** by an
energy onset (20 dB over each clip's own floor, held 50 ms) that shares nothing with any
detector scored. Silero VAD's boundaries alone reproduce the 272 ms baseline exactly —
the baseline's boundaries *are* speech onsets. Against the energy-defined speech start
Silero reads **214 ms, 100% within 0.3 s**; ReadAlong snapped to Silero onsets lands on
the same place. The two onset definitions disagree by ~0.2 s, more than the 150 ms target
itself, so on this instrument the target cannot be judged until "start" has one
definition — a truth problem, not an aligner one. The dataset-cut clips' 39 ms fits this:
our own cutter trims to speech. To settle it: hand-mark the 50 onsets (about 20 minutes of
listening), or adopt one onset rule for truth and scoring alike. Artifact:
`asr_japanese_leadin.json`; probe `app/experiments/asr_japanese_leadin.py`.

### 6.6 A check that cannot fail is not evidence

> **What this is.** Before a check is believed, it has to be shown failing on
> something it should reject.
>
> **Why it matters.** A guard that is silently inert looks exactly like a guard
> that is passing. Both print nothing and both go green.

**Metric** — checks whose rejecting case is exercised, over checks relied on.

**Current — OPEN, seven historical tranches plus the 2026-10-10 follow-up below.**
Tranches 1–5 audited guards found by their cost; the sixth (2026-09-19)
enumerated the 44 guard-shaped functions in the app and covered the 17 that
had no rejecting test. The seventh began the experiment-helper enumeration.
The remaining scope must distinguish those completed checks from unverified
helpers and external queue consumers; it is not a fresh audit of everything.

**2026-10-10 follow-up.** Merged [#1065](https://github.com/on22s/alexandria-audiobook2/pull/1065)
prevents failed transcription output from entering respelling scores;
[#1067](https://github.com/on22s/alexandria-audiobook2/pull/1067) migrates nine
legacy waits to exact chain identity while preserving deadlines, polling and
existing inspection-error behavior; and
[#1068](https://github.com/on22s/alexandria-audiobook2/pull/1068) excludes failed
training children from successful determinism comparisons even when stale
weight files exist. Focused acceptance/rejection checks and guard-removal
controls were exercised. The stale-weight negative-control fixture was
external, not a newly checked-in test suite. A bounded local CPU audit also
exercised the nested no-supervised-answer-token loss guard and subprocess
helpers; that scoped audit is not an exhaustive inventory of every driver.

**Still owed:** finish the remaining inline-driver/legacy-wait inventory and
verify external marker consumers against their actual producers. The remote
`.ready` consumer has not been located. A separate same-script empty-marker
resume mismatch has a proposed local fix, not an applied or published one.
Do not infer that either external workflow is repaired from the merged PRs,
or close 6.6 from passing CI alone.

**SEVENTH AUDIT TRANCHE, 2026-09-28 — the `app/experiments/` enumeration, first pass.**
126 guard-shaped functions in `app/experiments/`; a text search flagged 43 with no
rejecting test, and triage by reading them left the ones that protect evidence. Covered
now (`app/tests/test_experiment_guards_tranche7.py`, 13 tests), each with a case it must
refuse and one it must accept, and each shown RED with its guard removed:
- **the adapter-scale toggle, in all five copies** (`lora_serving_eval.set_adapter_scale`,
  and `set_scale` in `pdnc_eval`, `lora_scale_sweep`, `chinese_attribution`,
  `scale_vs_register`), against a stand-in server that honours the toggle, ignores it, or
  omits the scale — the check that stops a "base" arm being the adapter at scale 1;
- `ljspeech_prepare.split_by_book` — no book on both sides; an unknown book id refused;
- `attribution_hybrid.index_rows` — duplicate and missing ids refused;
- `blinded_listening._resolve_source` — a path outside the repository refused;
- `library_voice_fidelity_resume_20260831.is_valid_audio` — a truncated WAV is invalid.
Five copies of one guard is itself a Rule 15 finding, recorded, not refactored here.
At this tranche's close, the nested no-supervised-answer-token loss guard,
subprocess-failure helpers and shell waits were still owed. The 2026-10-10
follow-up above records the bounded checks and repairs completed since then;
its remaining inventory and external-consumer limits still apply.

**FIRST AUDIT TRANCHE, 2026-09-04.** Seven more checks could pass without
looking: the goal-evidence freshness gate explicitly returned PASS without a
check mode; five corpus/experiment audits accepted zero joined rows as a
completed result; and the TTS-boundary audit resolved a clean worktree from
the presence of an untracked data directory, so an explicit input could fail
before it was inspected. Each now has a rejecting test for an empty or stale
case, and the goal-evidence audit is regenerated and checked by `ready.sh`.
This strengthens the discipline but does not close the goal: the remaining
guards and comparisons have not all received a negative-control audit.

**SECOND AUDIT TRANCHE, 2026-09-04.** Stored experiment summaries are now
recomputed from their long-schema rows by the mandatory structural audit; a
summary/row mismatch stops regeneration instead of remaining a test-only
helper. The five new empty-scope guards also have accepting controls, proving
that they distinguish a real measurement from an empty one rather than merely
failing every invocation. LM Studio's missing-load-state rejection now has
both controls as well. A reported uncovered line in `verify_release.py` was
the executable module entry point, not another validation decision; normal
CLI verifier runs exercise it. The goal remains open while older guards are
audited tranche by tranche.

**FOURTH AUDIT TRANCHE, 2026-09-06.** Six checks were found unable to fail, in
one day, and four of them had been written that same day. The pattern is not
carelessness about tests — every one of these HAD a test, and the test passed.
It is that the rejecting case was never constructed.

- **The empty-arm guard could not see an arm that answered nothing.** #476 made
  `correct/n` return None when `n` is zero. Two FP8 arms hold 383 rows EACH
  with every `predicted` None and were written as `accuracy 0.0`. `n` counts
  attempts; nothing counted attempts that produced text. Twelve stored
  artifacts qualify. Fixed and rejecting-tested in #495.
- **The empty-holdout refusal could not see a SHORT holdout.** It refused zero
  clips and said nothing about six. `velvety_mezzo_30s_f_gothic` rejected 54 of
  60 candidates and quietly wrote six, and the gate scored a median over 6
  lines while every other adapter used 12 — same verdict format, different
  measurement. Fixed in #493.
- **The volume-level voice guard could not see clip-level contamination.** A
  volume of a multi-voice book contains every character in it; 10.7% of
  held-out clips were a different person. Fixed in #489.
- **A leak check compared BASENAMES across splits that renumber from zero**, so
  `train_0000.wav` and `val_0000.wav` could never collide however much they
  leaked. It reported CLEAN on a file compared against itself. It also lived
  inside a bash heredoc where no test could import it — a guard nobody can show
  failing because nobody can call it. Now `app/experiments/holdout_leak.py`
  with six tests, including the self-comparison it used to pass.
- **A test asserted the SOURCE of a guard rather than its behaviour.** It
  grepped `distill_eval.py` for the refusal's wording, which holds whether or
  not the refusal is reachable — wrap the block in `if False` and it still
  passes. It was committed in #494, a change whose entire subject was guards.
  The refusal is now `reject_duplicate_books()` and the test calls it, with an
  accepting control beside it.
- **Two ANALYSIS instruments, never committed, produced two withdrawn claims.**
  An ECAPA self-clustering rule reported zero foreign clips in a holdout known
  to hold seven, because with a third of the set foreign the outliers are
  similar to each other and stop being outliers. A cache-cosine gap rule
  flagged 1 of 68 and missed the one case with a known answer. Neither was a
  committed check, which is precisely why neither had a rejecting test — and
  both were reported as findings before being checked against a known case.

**What this tranche changes about the rule.** The first three tranches audited
guards that already existed. This one is about the moment of writing: four of
the six were introduced and tested on the same day, and passed. The discipline
that would have caught every one is narrower than "write a test" — it is
*construct the input the guard must reject, and watch it reject*. A test that
greps source, or that only exercises the accepting path, is the failure mode
this goal names, and it is now demonstrated from the inside.

**And the corollary from [[Rule 21]] earned again**: agreement is not
validation. `r=-0.843` was believed because it replicated an earlier `r=-0.598`;
both rested on the same contaminated holdouts and both were wrong. Two results
agreeing tells you they share a method, not that the method works.

**THIRD AUDIT TRANCHE, 2026-09-04.** Two downloaded FP8 diagnostics carried
766 empty predictions and 428 failed generation batches apiece, yet their
metadata said `validation: ok`; the missing offline FP8 kernel meant inference
never ran. The evaluator now preflights generation, all prediction experiments
reject an all-empty arm by default, and `distill_eval` independently requires
at least one accepted generation batch in every arm. The controls distinguish
one accepted batch from an arm whose every batch failed. Separately, the
stage-1-only probe returned `UNKNOWN` for all 176 rows: that is evidence that
its regex extraction method failed, not evidence that both model arms lost
attribution knowledge. Its paired one-pass control remained 72.7% base and
77.3% tuned. The goal remains open for the older, unaudited guards.

**EIGHT INSTANCES IN ONE DAY, 2026-09-04.** Not eight bugs. One bug, eight
disguises:

| what looked fine | why it proved nothing |
|---|---|
| `meta.validation: "ok"` on an all-empty FP8 artifact | the guard was behind `contract.get("require_any_prediction")` and nobody asked |
| "133/133 prompt hashes identical" across two runs | every `prompt_sha256` was `None`; `None == None` |
| four new tests, all green | all four had `skipTest`-ed |
| `DONE arm rc=0` in the queue log | `$(date -Is)` ran first and destroyed `$?` |
| index `--check` passing all day | it reads COMMITTED files; seven artifacts were never committed |
| two adapter transfers reported "corrupt" | `find \| sort` collates differently per machine |
| `tts_output_validation.py` reported "never run" | the artifact is named after its SUBJECT, not the script |
| the evidence test passing where it was written | its scope came from `os.listdir`, not from the commit |

**THE SHAPE IS ALWAYS THE SAME:** a check whose PASSING state is
indistinguishable from its NOT-LOOKING state. Zero skips because zero ran.
A hash of nothing equalling a hash of nothing. An index that is perfectly
consistent with an incomplete set.

**FIFTH AUDIT TRANCHE, 2026-09-12.** Three more, all from the four-GPU adapter
campaign, and all of the shape the fourth tranche named — the rejecting case
was never constructed:

- **A wait that could never end.** The cloud Muse queues waited for a seeded
  checkpoint with `test -s marker`, and the helper that delivers the seed
  created the marker with `touch`. A zero-byte file never satisfies `-s`, so
  the queue would have waited forever on a seed that had arrived — and did,
  for 1.5 h on 2026-09-11, until a person read the log. It had passed every
  earlier run only because every earlier run was unseeded and never reached
  that line. Not repo code, so not a repo test; it is here because the
  discipline applies to a shell script exactly as it does to a guard.
- **A validator that rejected the right thing at the wrong granularity.** One
  spoken line in a 10-line attribution window came back `NARRATOR`;
  `validate_attribution` rejected the response, four identical retries at
  temperature 0 returned the identical response, and `lora_serving_eval`
  recorded *every* gold row in the window as `batch_failed` — the nine the
  model got right included. The two base-arm rows unanswered in every Gemma and
  Qwen artifact of the campaign are this. Fixed in #535 with the rejecting
  case constructed first: the exception now carries the rejected response, the
  harness scores it row by row, and the test asserts that the `NARRATOR` line
  alone stays unanswered while the rest are scored. It changes the harness
  fingerprint and was held out of the campaign rather than mixed into it.
- **The all-empty-arm guard exists, and the boxes that produce artifacts do
  not have it.** `require_any_prediction` (third tranche) lives in
  `app/experiments/manifest.py`; the three A6000 instances ran an `app/` from
  2026-07-29 and the A100 one from 2026-08-30; all four predate it. Three Muse artifacts with 0/768 LoRA answers
  were therefore written with `validation: "ok"` and `git.commit: null`. The
  local structural audit caught all three on commit
  (`artifacts_that_generated_nothing` 12 → 15), which is the guard doing its
  job — one hop later than it should. A guard audited on the machine that runs
  tests is not a guard on the machine that runs measurements; the
  per-instance `harness_sha256` in every artifact records that they differ
  and nothing yet refuses on it.

**What this tranche adds to the rule.** The first two are the same defect the
fourth tranche demonstrated from the inside — a check whose failing branch was
never exercised — but they were found by their *cost* (idle GPU hours, two rows
per artifact), not by an audit. The third is new: a rejecting test that passes
in the repository says nothing about a copy of the code that never received
it. An artifact whose `git.commit` is null was produced by code the repository
cannot identify, and the campaign produced thirty-one of them.

**SIXTH AUDIT TRANCHE, 2026-09-19 — the first one done by enumeration
rather than by cost.** Every function in `app/` and `app/routers/` named
like a guard (`check_`, `verify_`, `validate_`, `require_`, `refuse_`,
`guard_`, `gate_`, `ensure_`, and their private forms) was listed — 44 — and
the suite searched for a test that calls it inside a rejecting assertion.
**13 had never been called by any test; 4 more were called only on their
accepting path.** Among the thirteen were the guards that matter most when
they are wrong: `_require_safe_filename` (every user-supplied name),
`_validate_voicelab_path` (a pipeline script must not live in an upload
directory), `_validate_local_llm_base_url` (the endpoint allow-list, including
the `thundercompute.net` suffix rule), `_validate_ssh_alias` (an alias
beginning with `-` is an `ssh` option), `validate_persona_payload`,
`check_text_loss` (a review pass that dropped a fifth of the words),
`_require_failed_unit` / `_require_script_speaker` (two route 4xx guards),
`check_disk_space`, `_validate_present_fields` (a wrong-typed stored setting)
and the four benchmark fixture validators.
`app/tests/test_guards_sixth_tranche.py` constructs the input each must
reject and watches it reject — a public API host, a look-alike
`thundercompute.net.evil.com`, `-oProxyCommand=…`, an 80% word count — with
an accepting control beside each.

**What was found: no inert guard, and one contract I had wrong.** All
thirteen reject what they should. The one test that failed was mine:
`_require_safe_filename("../../etc/passwd")` does not reject, it flattens to
`_.._etc_passwd` — one path component with no separator, which is the
contract (a literal `..` inside a name cannot climb). The rejecting test now
asserts *that* — no separator survives, the result equals its own basename —
instead of a rule the guard never promised. A tranche that finds every guard
sound is still worth its cost: before it, "these thirteen reject bad input"
was a belief; after it, it is a measurement, and a regression in any of them
now fails a test named for the attack it stops.

**Target — every guard, linter and comparison relied on carries a test that
fails without the fix, and any comparison of two identifiers requires them to
EXIST before equality means anything.**

**Rule 21 already says this for METRICS** - validate the instrument before
trusting 5,000 readings. Today extends it to the machinery around them:
guards, linters, transfers, and greps. `measure_respellings` was the expensive
version; `require_any_prediction` was the cheap version, and it was cheap only
because someone happened to look.

**The counter-discipline costs a line.** `test_exit_code_is_not_destroyed`
asserts its own regex still matches the offending line. `test_empty_predictions`
asserts an all-empty arm IS rejected AND that one real prediction passes.
`test_batch_identity` asserts two NULL hashes compare EQUAL, so a comparison
must require existence first. None of that is clever; it is just refusing to
believe a green result that has never been shown red.

---

### 6.5 Someone has looked at the audio

> **In short.** Every audio number in this document summarises a sound nobody
> has heard or seen. A mean hides the failure that a picture shows in a
> second: a clip that is half silence, a voice an octave out, a boundary in
> the wrong place, a "reference" recording that is the wrong speaker.
>
> **This has already cost twice.** The Chinese arm scored `human_vs_human`
> 0.691 while its own arms reached 0.720 and 0.765 — a narrator matching
> herself worse than a synthetic voice matched her. It took writing an
> anchor-validity check to notice, and a spectrogram would have shown it
> immediately. On 2026-08-16 Japanese held 28% CER across base, large-v3 and
> the hybrid alike; three models spanning a 20x size range agreeing that
> precisely is not a model problem, and no one has yet looked at the clips to
> see what it is.

**Metric** — audio arms whose clips have a rendered view before their numbers
are believed.
**Probe** — `app/experiments/voice_compare_view.py` (waveform, mel-spectrogram
and f0 against the human, per line) and `app/experiments/asr_clip_view.py`
(waveform, spectrogram, reference and hypothesis, for the clips an ASR arm
scored worst).
#### A person listened, and heard something no metric here measures — 2026-08-21

`listening_verdicts.json`. The first human ratings this project has ever
carried: 3 of the 10 character pairs in `character_distinctiveness.json`, one
rater, unblinded. The distinctiveness numbers held up — the pair at 0.9
semitones drew "probably_different… sometimes sounds like a little girl but
not always", and both pairs above 6 semitones drew "clearly_different", so the
ordering the metric gives matches what was heard on all three.

**The verdicts agreed. The notes did not.** Two of the three say the audio is
*bad* — "the highs of it were breaking, like the character's voice was
cracking, it was very bad", "very unpleasant". Both point at one clip,
`chapter_audio/2702aec220b0.wav` (Subaru, `lora`), which appeared in both
rated pairs. Nothing in this document measures that. Distinctiveness, f0
spread, speaker similarity and duration ratio can all be MET on a clip a
listener calls unpleasant, and on this evidence at least one of them is.

That clip carries **the highest median f0 of Subaru's 15 clips, 386.5 Hz
against the character's own 264.8 Hz** — about 7 semitones above centre. It is
one clip heard twice, so "this render is bad" and "the voice breaks when
pushed high" both fit; three higher-pitched Subaru clips and a control were
sent to the rater on 2026-08-21 to separate them, and are unanswered.

**A cracking metric was built and discarded before it was used** ([[Rule 21]]).
Frame-to-frame f0 jumps above 6 semitones looked diagnostic on Subaru
(12–28% of frames) until the NARRATOR — whose audio drew no complaint — scored
10.4–17.8%, overlapping Subaru entirely and exceeding the flagged clip's
15.9%. It measures YIN octave errors, not audible cracking. Recorded in the
artifact so it is not rebuilt.

**Current** — **6 views and 3 rated pairs, still OPEN.** Three views from 2026-08-06 (`ljspeech`,
`kokoro`, `aishell3`) and three added 2026-08-16: `kokoro_same_speaker.html`,
`aishell3_SSB0748.html`, and `asr_clip_view/japanese_worst.html` — the ten
worst-scoring Japanese clips with their waveform, spectrogram, reference,
what the model returned, and the audio to play.

The second of those paid for itself the day the goal was written. Reading the
worst clips beside their transcripts is what showed the Japanese "error" was
kanji-versus-kana rather than mishearing, which turned a 28.7% CER into 9.9%
and moved 5.4's transcription condition from failing to met — a mean could
not have said that, and had not, across three backends and six weeks.

**Still unlooked-at:** the honest retrains, both reference-rank campaigns, the
21 identity gates, and the promoted adapters now shipping.

#### Ten of the shipping adapters have now been heard, blind — 2026-09-12

`shipping_voices_listening_20260912.json`. The gap this goal names last —
*"the promoted adapters now shipping"* — was listened to for the first time:
ten promoted adapters chosen to span the identity gate's ECAPA range (0.47 to
0.73), each presented as the human `ref_sample.wav` beside the gate's own
`identity_check/check_0.wav` (the exact audio the gate scored, not a fresh
render), shuffled and labelled A–J with the key held off the page. One rater,
the project owner, blind to both the names and the scores; 128 kbps MP3
transcodes; on a phone, headphones not recorded; no free-text notes were left.

| adapter | gate ECAPA | same voice /5 | defect ticked |
|---|---:|---:|---|
| husky_tenor_30s_m | 0.47 | 4 | — |
| breathy_alto_50s_f_fantasy | 0.50 | 5 | — |
| breathy_tenor_18s_m_supernatural | 0.53 | 3 | **words cut off** |
| crisp_mezzo_30s_f | 0.56 | 5 | — |
| breathy_mezzo_20s_f_scifi | 0.60 | **2** | — |
| gravelly_baritone_50s_m_scifi | 0.63 | 5 | — |
| husky_baritone_35s_m | 0.66 | 4 | — |
| warm_bass_50s_m_fantasy | 0.69 | 5 | — |
| crisp_tenor_20s_m | 0.72 | 5 | — |
| silky_mezzo_30s_f_supernatural | 0.73 | 5 | — |

Measured: 8 of 10 rated 4–5 as the same person with nothing wrong; the four
highest-scoring all drew 5 and the lowest-scoring still drew 4. Spearman rho
between gate ECAPA and the rating is 0.40 (p = 0.26; 0.42 against the
shipped-adapter ECAPA) — a lean in the expected direction, not a result at
n = 10. The two failures sit in the *middle* of the score range, and neither
is something ECAPA can see: a cut-off word is a completion defect (the same
kind 7.1 found blind in its `very_fast` arm), and an adapter at 0.60 that a
listener hears as a different person is the case the 2026-09-06 check could
not reach, because that check only had a +0.3 gap to test.

What this changes: 10 of the ~21 promoted adapters are looked at; 11 are not,
nor are the honest retrains or the reference-rank campaigns. What it does not
settle: both failures are one rating each from one rater with no note, so they
are leads for a second listener — ideally not the owner — rather than
verdicts. The booth stays up for that; the store keeps every rater apart.

#### The honest retrains, heard as same-line pairs — 2026-09-12

`honest_retrains_listening_20260912.json`. A stronger design than the session
above: for ten of the `retrain_honest` adapters, one held-out line played
twice — the person's own recording and the adapter reading the same words —
with a coin deciding which came first. The rater (project owner, blind to
names, scores and the coin) said which clip was the human, whether the two
were the same voice, and what gave the synthetic one away. Desktop, 128 kbps
MP3, headphones not recorded.

| adapter | role | held-out ECAPA | picked the human | same voice /5 | what was heard |
|---|---|---:|---|---:|---|
| husky_tenor_30s_m_literary | control | 0.73 | ✓ | 5 | clean |
| warm_baritone_40s_m_2 | control | 0.71 | ✓ | 5 | clean |
| husky_baritone_20s_m_anime | failure | 0.69 | ✓ | **1** | "went into a doomloop" — robotic, cracking, cut off, noise, mumbled |
| warm_baritone_40s_m_fantasy | failure | 0.67 | **✗** | **1** | "one is female and the other is male" |
| warm_tenor_25s_m_military | failure | 0.65 | can't tell | 5 | clean |
| breathy_tenor_18s_m_supernatural | failure | 0.54 | ✓ | **1** | wrong sex, "said tongue incorrectly" |
| warm_tenor_20s_m | control | **0.38** | ✓ | **1** | "one is female and the other is male" |
| velvety_mezzo_30s_f_gothic | failure | **0.20** | **✗** | 5 | clean |
| warm_alto_50s_f_gothic | — | — | ✓ | 5 | clean |
| silky_baritone_45s_m | — | — | ✓ | 5 | clean |

Measured: 7 of 10 human clips identified, 2 wrong, 1 undecidable. Six pairs
rated 5/5 the same voice; four rated 1/5. **Three renders came out the wrong
sex** for the person on the same line, and one looped into noise. Measured
against the metric: the adapter with the LOWEST held-out ECAPA in the study
(0.20) was rated 5/5 and its render was taken for the human; two adapters at
0.67 and 0.69 — above the 0.45 gate — were rated 1/5 with a defect no listener
could miss. Only the control that collapsed to 0.38 was caught by both the
metric and the ear.

Inference: on these ten, held-out ECAPA and a listener disagree in both
directions, which is a stronger form of what the first session found (rho
0.40 at n = 10). The metric separates catastrophic collapse from working; it
does not see a wrong-sex render or a looping one, which are the two failures
that end an audiobook. Not settled: each is one render at one seed, so "this
adapter is broken" and "this render was" are not yet separated — a second
seed on the four 1/5 pairs is the next cheap step — and a pitch check on the
three wrong-sex pairs would say whether the adapter learned another speaker
from a multi-voice source (memory `lora_datasets_are_tone_mixtures`) or the
render simply drifted.

Both sessions together: 20 pairs heard, 4 defects found that no number in
this document reports, one rater. **Still OPEN**; the remaining unheard sets
are the 11 other promoted adapters, the 12 other honest retrains, both
reference-rank campaigns and the 21 gates.



**The gates could not be looked at, and now can.** `verify_adapter_identity.py`
records one number and a verdict - `median_ecapa`, `passed` - with no rows and
no clip paths, so nothing said which audio a gate had scored. The audio was
there the whole time: the gate renders into `<adapter>/identity_check/` and
leaves it, 95 such directories exist, and it consumes the dataset's val split
in order, so `check_<i>.wav` is the model's reading of val line `<i>`.
`gate_view.py` reconstructs the pairs without regenerating anything - which
matters, because a regenerated clip is a different sample and could not explain
the number already recorded. Four rendered 2026-08-20, deliberately spanning
the range: 0.034 and 0.393 (both FAIL) against 0.752 and 0.781 (both PASS).

**And the views are not in the repository.** Every one of the six this goal
credits is untracked - they are 9-18 MB of HTML with the audio embedded, and
the view directories are gitignored on purpose. Seventy gates at ten megabytes
each is not a repository, so that will not change. But it means this goal's
evidence has never survived a clone, which is the condition 6.1-6.3 exist to
prevent. `audio_views.json` is the part that does survive: for each view, the
arm, the file, its size and SHA-256, and the gate number it was rendered to
explain. It records `looked_at: false` for all ten, because rendering is not
looking and this goal is about the looking.

**Target — a rendered view for every audio arm whose numbers appear in this
document.**

Neither probe is a metric and neither should become one. Comparing raw
waveforms sample-by-sample is meaningless for TTS — two identical-sounding
readings differ completely in phase and micro-timing. Eyes are for catching
the gross failure a number hides, not for ranking arms.

---

## 7. The finished audiobook


### 7.1 A listener prefers what we ship

> **What this is.** Playing finished audio to a person and asking which
> version is better, without telling them which is which.
>
> **Why it matters.** Every other goal in this document measures a part:
> whether the right character was credited, how close a voice sits to its
> target in cosine distance, whether a clip's duration falls in a band. Not
> one of them measures the thing the project actually makes. Each goal's box
> opens by explaining why it matters "to someone listening" — and then no goal
> asks anyone to listen. A pipeline can pass all twenty-five and still produce
> an audiobook nobody wants to hear, and nothing here would notice.
>
> **Why this is reachable now.** The instrument is already built and sealed.

**Follow-up listening completed 2026-09-30.** One listener scored 24 blind
chapter pairs; all four preference controls passed. Among twenty real
comparisons, four workers were preferred eight times, sixteen workers seven
times, with five ties. Three real pairs carried cutoff complaints involving
the sixteen-worker arm (one also involved four-worker audio). These selected
problem cases establish neither a preference winner nor equivalence.
The original voice retest has 17/18 similarity ratings, with the missing
rating retained; a ten-pair diagnostic also reproduced the runaway complaint
and a line-specific similarity discrepancy. Details and limits:
[chapter report](docs/results/thunder-fullchapter-speed-2026-09-30.md) and
[voice follow-ups](docs/results/thunder-completed-followups-2026-09-30.md).
The goal remains OPEN: one listener, enriched selections, and native Japanese/
Chinese pronunciation and listening validation deferred to fluent raters.
The older byte-identical instruction arm is not repaired by these tests.

**Metric** — blinded preference between paired renders of the same passage.
**Probe** — `app/experiments/blinded_listening.py`, which renders the sets and
conceals the key in `ab_test_runtime/blinded_listening_concealed_key.json`.
#### The package has been rated — 2026-08-22

`blinded_listening_ratings.json`. The 20-clip package was rated in one
sitting of about ten minutes and unblinded against the sealed key afterwards;
`key_sha256_verified` is true, so the ratings were made before the key was
opened.

**The positive controls passed 3 of 3.** Every control went the same way
(`preferred_very_slow`), which is the check that says the rest carries signal
at all: the rater hears a real difference and is consistent about its
direction. Nothing below would be worth reading if this cell had failed.

**Current** — **BASELINE RECORDED, goal still OPEN.** The measurement exists.
What it establishes is mostly negative, and one cell of it is not a result
about audio at all:

| what was compared | outcome |
|---|---|
| positive controls | 3 / 3 preferred `very_slow` |
| per-line instruction, 4 sets | **0 sets won** |
| per-character instruction, 4 sets | **no-op — see below** |
| `scene_aware` vs shipped casting | shipped casting preferred |

**The per-character instruction arm never changed the audio.** Hashing the
wavs — not reading the key — shows all 4 of its sets render EXACTLY the file
that no instruction renders. Every "instruction" set was therefore partly a
clip compared against itself, and the rater's "no difference" was correct for
a reason invisible to them. This is [[Rule 21]] again from a new direction:
the instrument was sound and the *arm* was hollow, so a real listening session
was spent partly on a comparison that could not have had an outcome. **Do not
quote the instruction comparison as four sets; it is at most two.**

**`scene_aware` casting lost**, and took the worst delivery and emotional-fit
scores in the run — 1 and 1. That is one rater on two sets and is not a
decision on its own, but it points the same way as goal 1's narrowing result:
scene-narrowed context has now lost twice, on different measures.

**Two defects were found blind**, neither of which any metric here reports:
the `very_fast` arm truncates words ("*A cut off mid word very bad*", set 8
clip A), and set 5 drew "*some are natural and some are robots*" on **both**
arms — a complaint about the shipped voice itself, not about the comparison.

**Still no target, still deliberately.** A preference threshold invented after
one rater and one session would be the same invented number the rules forbid.
What has changed is that the goal is no longer unmeasured — it is measured
once, thinly, by a non-naive rater.

**What this goal now needs.** The non-owner listener requirement received
its first evidence on 2026-09-13 (below); the 2026-09-30 chapter and voice
follow-ups add different, still limited listening evidence. The `per_char`
arm-isolation implementation was repaired in
[#537](https://github.com/on22s/alexandria-audiobook2/pull/537):
`app/experiments/instruct_listening.py` clears inherited styles, supplies each
arm's instruction explicitly and rejects byte-identical renders. Existing
`app/tests/test_instruct_listening.py` checks those distinctions. This is a
harness repair, not listening evidence. The manifest
`ab_test_runtime/experiments/instruct_listening_fixed.json` records an August
22 run, before that repair; its filename does not establish a post-fix audio
contrast. Verify post-fix harness/input provenance, decoded audio and per-line
arm hashes before preparing or rating a replacement comparison. The current
repository audit did not verify a post-fix rendered package; local assets
were not inspected. Fluent Japanese/Chinese validation of the existing
packages remains pending. These sittings do not establish broad audiobook
preference or a new passing threshold.

#### The ECAPA gap is audible, and it was checked blind — 2026-09-06

Every adapter conclusion in goal 2.7 rests on ECAPA cosine, and until today
nobody had asked whether it corresponds to anything a person hears. Eleven
blinded sets, the prediction written into `adapter_listening.json` BEFORE the
rating, the key sealed and its sha256 verified afterwards:

| sets | ECAPA gap | chose the higher-scoring arm | couldn't tell |
|---|---|---|---|
| 4 | **+0.315** | **4 of 4** | 0 |
| 4 | −0.017 | 2 | 2 |

**The prediction held.** Where the metric reports a large gap the rater picked
the higher-scoring arm every time — on IDENTICAL sentences, with the arms
shuffled between slots, so the choice cannot come from content. Where the
metric reports nothing, the rater could not tell in half the sets and never
once preferred the other arm. **ECAPA tracks an audible difference at this
scale**, which is the assumption every number in 2.7 was resting on unexamined.

**THE CONTROLS ARE VOID, and the rater is who found it.** The three
positive-control sets paired the reference against a foreign narrator reading a
DIFFERENT sentence, because the builder took clip `<index>` from that adapter's
own holdout rather than the trained adapter's line. The rater flagged all three
unprompted — *"those ones had the wrong wavs compared, didn't [match] lines
entirely"* — and they are exactly the three. So 3-of-3 shows that a MISMATCH is
noticeable, not that speaker identity is, and it must not be quoted as a passed
control.

That leaves this result without a positive control, which is a real weakness
and not a footnote: the controls exist to show the rest carries signal.
`blinded_listening_ratings.json` earned its reading by passing 3 of 3 genuine
controls; this one has not. The eight test sets stand on a different property —
same line, same holdout, only the arm differing — which is why they cannot be
answered from content, but a rebuilt control is needed before this is leaned on.
`adapter_listening.py` now REFUSES to build the control rather than pairing
mismatched lines, since generating the foreign voice on the trained adapter's
own line requires a TTS pass.

**Evidence** — `adapter_listening_ratings.json`, `adapter_listening.json`.

**Limitations, as recorded in the artifact.** One rater, one session, eight
sets. The instruction comparison is weaker than eight sets suggests. The
`voice_distinction` question is hard to read on the two-clip sets and must not
be pooled with the three-clip ones. The rater is the project owner, not a
naive listener.

**The method was already known to work.** On 2026-08-19 the same person rated
nine terms of the respelling separator comparison
(`earcheck_separator_results.json`) — four takes each, shuffled per term, key
held in a file the page never contained. It produced a usable result at
p=0.020, agreed with the pause measurement, and its free-text notes identified
the mechanism. As there, the notes here found more than the ratings did.

**Second sitting with a real positive control — 2026-09-13, and the first
verdict does not reproduce.** The 09-06 package's controls differed in
content as well as voice; `adapter_listening_controls.py` now has the foreign
narrator read the reference line itself, and `adapter_listening.py` builds
only from those. Same eight comparison pairs, three new controls, slots
reshuffled (seed 20260913), rated blind on a page whose answers were saved as
made; the sealed key's sha256 was in the public manifest before the first
rating and matched after the last.

| class | 09-06 sitting | 09-13 sitting | registered prediction |
|---|---|---|---|
| controls, same words | 3/3 — but rejected by content | **3/3, rejected by voice** ("B was a woman") | rejected in all 3 |
| large gap (+0.315 ECAPA) | shipped 4 of 4 | shipped 2, rebuilt 1, same 1 | shipped clearly and consistently |
| no gap (+0.017) | shipped 2, cannot tell 2 | shipped 3, rebuilt 1 | near chance |

The controls now certify the package, and on the certified sitting the
large-gap class is near chance, which is the falsifier the prediction
registered: *"both classes near chance means ECAPA is not measuring audible
speaker identity at this scale."* Pooled over both sittings the large-gap
class is 6 shipped, 1 rebuilt, 1 same — suggestive of the direction ECAPA
gives, not the clear preference it predicted. A 4-of-4 and a 2-of-4 from the
same rater on the same clips a week apart is the measurement's own
repeatability, and it is wider than the effect. What this is not: it is not
evidence that the 0.315 gap is spurious; it is evidence that four lines and
one rater cannot see it, and that the 09-06 HELD was one draw.

The notes again found what the ratings could not: *journal* said as "johnal"
on **both** baritone arms (sets 00 and 08 — shipped and rebuilt alike, so it
is the base model or the text, not the adapter), *bloody* as "bloudly",
*shone* wrong on the foreign voice, and both alto arms losing the deeper
register the human opens with (sets 04, 06). None of those is a speaker-identity
question and none is measured anywhere in this document.

**Evidence** — `adapter_listening_v2_ratings.json`,
`adapter_listening_v2.json`, `adapter_listening_v2_concealed_key.json`
(committed after rating; the manifest carries its hash from before). One
rater, computer speakers, four lines per class.

**A naive listener, on content-neutral controls — 2026-09-13, and the
prediction holds.** A separate package had been waiting since 2026-09-06 for
a rater who is not the project owner (`second_rater_listening.json`, built by
`second_rater_package.py`): the same eight comparison pairs, but its three
controls pair the reference against one more recording of the same narrator
and one of a stranger, **both different sentences from the reference**, so
content cannot carry the answer in either direction. A friend of the owner
rated it blind on a page with the clips embedded; the shared link served a
pinned older version on which trials 9–11 would not play, so those three
were re-served alone and rated the same day, and the three "can't tell"
answers the dead trials produced are discarded. Key hash recorded in the
manifest before rating, verified after.

| class | 09-06 owner | 09-13 owner (v2) | **09-13 naive listener** | registered prediction |
|---|---|---|---|---|
| controls | 3/3, by content | 3/3, by voice, same words | **3/3, different words** | rejected in all 3 |
| large gap (+0.315) | shipped 4/4 | shipped 2, rebuilt 1, same 1 | **shipped 3, can't tell 1, rebuilt 0** | shipped clearly and consistently |
| no gap (+0.017) | shipped 2, can't tell 2 | shipped 3, rebuilt 1 | shipped 2, rebuilt 1, can't tell 1 | near chance |

Measured, kept apart from what it means: the listener who has never heard
these voices passed the only controls in this project that content could
not have passed for him, then heard the 0.315 gap in three of four pairs
and never picked the other arm, and read the 0.017 gap as noise. That is the
prediction as registered, on the rater the goal has wanted since it was
written. Three sittings over one week now read 4/4, 2/4 and 3/4 on the
large-gap class — 9 of 12 for the arm ECAPA scores higher, 1 against, 2 can't
tell — which is the pooled reading to quote, and the reason the owner's
second sitting is not read as a refutation. n=4 per class per sitting, two
adapters, three sittings; the claim it supports is that ECAPA's direction is
audible at a 0.3 gap, not that its magnitude is.

**Evidence** — `second_rater_ratings.json`, `second_rater_listening.json`,
`second_rater_concealed_key.json`; both rating pages are named in the
ratings artifact.

---

# Part II — Met

*Measured at or beyond target, each keeping a test so it stays there. Nothing here needs work; it needs not to regress.*

## 1. Speaker attribution — who says which line

### 1.1 Accuracy on the four annotated books

> **What this is.** The app reads a novel and decides, line by line, which
> character is speaking. This measures how often it gets that right.
>
> **Why it matters.** This is the decision the whole app rests on. If a line is
> credited to the wrong character, it gets read in the wrong character's voice.
> A listener hears the villain speaking in the heroine's voice and the scene
> falls apart — and no amount of beautiful narration fixes it, because the
> mistake happened before a single word was spoken aloud.
>
> **Why 75% is reachable.** The app can run on a small model on your own
> machine, or a very large one rented in the cloud. The big cloud model is
> better — but only by about two points. Two of the four books already clear
> 75% locally. We are asking the local model to do what it nearly does already,
> not to make a leap.

**MET 2026-09-28, on the record already here.** The target is 75% locally on each of the four
books. The `michel2_full` result recorded below — Qwen3.8-27B UD-Q4_K_M, reasoning low, one
harness, 768 rows — clears it on every book: local_series_0103 94.3, local_tag_04 88.6, local_series_0016 88.7,
local_series_053 85.8 (89.8 overall; `michel2` 90.9). The 2026-09-15 Muse result that first
closed the four-book mean missed local_tag_04 (71.6). The section's remaining question — ranking
the campaign adapters at the product window rather than batch 1 — is answered in RECIPES'
product-window rows (Qwen3-14B mixed +7.8, Muse tplfix +4.4, the Gemma pair) and is a
ranking question, not this target. Moved to Part II.

**Metric** — percent of gold-labelled lines assigned the correct speaker.
**Probe** — `app/experiments/` arms, aggregated in `results_index.csv`.
**Current** — best local arm per book, 616 scored arm rows:

| book | best local (qwen3-14b) | best cloud (llama-3.3-70b) | gap |
|---|---|---|---|
| local_series_0103 | 84.4% | 86.8% | 2.4 |
| local_tag_04 | 81.5% | 82.6% | 1.1 |
| local_series_0016 | 72.9% | 74.8% | 1.9 |
| local_series_053 | 69.1% | 69.8% | 0.7 |

**Target met by the shipped Muse arm, 2026-09-15.** A four-book Muse-Glimmer-30B
base run with reasoning-low, the product window, and JSON-schema output scored
**623/768 (81.1%)**, with no unanswered rows. Per-book results were local_series_0103
332/385 (86.2%), local_tag_04 63/88 (71.6%), local_series_0016 106/133 (79.7%), and
local_series_053 122/162 (75.3%). This is a measured four-book result under a
single harness and closes the 75% accuracy target for 1.1; the older Qwen table
above remains for historical comparison.

**The prompt family and two new bases, 2026-09-17/18.** With the
`michel2_full` prompt (`app/attribution_prompt_variants.py`; a system prompt
with a minor-speaker rule, the window as a marked passage with the previous
window's speakers, and 2,000 characters of surrounding text before and after)
and reasoning low, the same 768 rows under one harness read: Qwen3.8-27B
UD-Q4_K_M **89.8** (`michel2` **90.9**, the best local number on record;
local_series_0103 94.3, local_tag_04 88.6, local_series_0016 88.7, local_series_053 85.8),
Qwen3.6-35B-A3B UD-Q4_K_XL **89.6**, its 13.2 GB IQ3_XXS quant **88.0** and
its 10.0 GB IQ1_M **85.0**, Qwen3-14B **82.0** (from 66 under the shipped
prompt), Muse-Glimmer-30B unchanged at 81.5 (its michel2 cells are queued);
DeepSeek v4-pro, the cloud ceiling, **94.9** thinking off and **95.4**
thinking low. Every one of these clears 75% on every book except the two
5 GB models (Qwen3.5-9B 71.9, Qwen3-8B 71.7, both under 50% on
local_series_053). Artifacts
`lora_serving_eval__{qwen38-27b-q4km,qwen36-35b-a3b-*,qwen3-14b-*,deepseek-v4-pro-api-cleangold-*}-*-20260917.json`;
the full grid is RECIPES "Prompt variants × bases". These are base models
with no adapter; the shipped default is still Muse + the shipped prompt
because Muse is the one base on which the family has not yet been measured
(see 1.3 for the held-out check on the same prompt).

**New held-out LoRA evidence, 2026-08-24.** The
`adapter_author_heldout_balanced` adapter scores **302/385 (78.4%)** on the
scoreable local_series_0103 hard-subset lines, against **245/385 (63.6%)** for the
base model in the same run (`lora_serving_eval__new-author_heldout_balanced-local_series_0103.json`).
local_series_0103 was not part of its twenty-novel PDNC training set. This clears the
75% target for this one book under this new arm, but it does not close 1.1:
the adapter has not yet been measured on local_tag_04, local_series_0016 or
local_series_053 under the same harness. The hard-subset score is not directly
comparable to a whole-book PDNC score.

#### The wide context arrived, and it is worth 12.7 points — 2026-08-21

`two_stage_attribution_w3200.json`, 2,494 PDNC rows, the window widened from
400 to 3,200 characters as [[Rule 1.3]]'s context audit indicated:

| quote type | n | accuracy |
|---|---|---|
| Anaphoric | 723 | **71.2%** |
| Explicit | 543 | 64.5% |
| Implicit | 1228 | 62.9% |
| **overall** | **2494** | **65.6%** |

Against the 52.9% this document records for Explicit at the old window, that is
**+11.6 points on Explicit** and 65.6% overall. The ordering is strange in a way
worth following: **Anaphoric now outscores Explicit**, though Explicit names the
speaker beside the line and should be the easy case.

> This paragraph used to add "still far from the 99.3% the field reports on
> Explicit". That comparison is withdrawn. The 99.3% is measured with GOLD
> character mentions and the gold character list, which resolves for free what
> our arm must infer, and the authors call the setting unrealistic themselves.
> `external_comparability.json` records every external number this project
> cites with the protocol behind it; of seven, one transfers — Elson's .99,
> which we reproduced ourselves at **.9899** on the same pattern in our own
> data. The clearest warning is a single paper reporting zero-shot GPT-3.5 at
> **10.9%** on one corpus and **70.1%** on another, sixty points apart from
> protocol alone.

**The remaining error is mostly selection.** The gold speaker is in the
candidate roster for **100%** of rows, and the model answers something else on
857 of them.

> "Nothing is missing from the prompt" was too strong, and is corrected here.
> For quotations split by narration — `"Bah!" said Scrooge, "Humbug!"`, 31.3%
> of PDNC — the attribution sat between the parts and reached neither context,
> so among Explicit rows the annotator's own referring expression was absent
> from everything the model saw **69.1%** of the time against 1.6% for
> single-part quotes, costing 11.0 points. Fixed in #385; the fixtures now
> carry `inner_narration` and the prompt can show it. What remains after that
> is selection: single-part Explicit rows have the evidence 98.4% of the time
> and still score .717.

#### Context stops paying after 3,200 characters — 2026-09-06

The window that bought +11.6 points on Explicit does not keep buying. Two more
widenings, each scored against w3200 **on the identical quotations** rather
than on its own row count:

| window | n (paired) | accuracy | change | moved | McNemar |
|---|---|---|---|---|---|
| w3200 | 600 | 64.8% | — | — | — |
| w8000 | 600 | 60.5% | **-4.3 pts** | +41 / -67 | p = 0.016 |
| w16000 | 600 | 56.8% | **-8.0 pts** | +56 / -104 | p = 0.0002 |

Both losses are significant and the damage scales with the window, so this is
not noise around a plateau: **more context actively hurts.** Whatever the model
gains from a wider window it more than loses to the distraction of it.

The pairing is the whole result and was nearly missed. The sweep ran under the
default `--limit 200` per fixture, so the raw files hold 600 rows against
w3200's 2,494; comparing the summary percentages would have compared different
quotations at different windows and measured mostly which subset each arm drew.
The join is on quotation id after stripping the window from the fixture name,
which is the only reason these are 600 paired differences rather than two
independent samples.

This closes the "widen it further" branch of [[Rule 1.3]]'s context audit and
agrees with the earlier per-book finding that widening w1->w4 was
book-dependent rather than a fix (**-5.0 on local_series_0016**). Supply is not the
binding constraint; [[attribution_selection_not_recall]] says the roster
already holds the right name 85% of the time and the model picks it 29.9%.

#### Every published PDNC number is measured with the alias oracle — 2026-09-06

The literature search that produced the LLaMa3 entry named ONE difference that
was not an oracle, and it has now been tested and refuted:

> *"the difference that is NOT an oracle is context width - they use 4096
> tokens (~16k characters) where our widest tested window is 3,200"*

That was the actionable half of the 0.906 comparison. The sweep above widened
the window exactly as indicated and **lost** 4.3 points at w8000 and 8.0 at
w16000. The lead is closed, and reading further wins into "just widen it like
the paper did" is closed with it.

It is closed twice over, because the current state of the art reports the same
thing from the other direction: `Fast and Accurate Quotation Attribution in
Literary Texts` (arXiv 2608.02359) measures 500 -> 2000 tokens as worth **+1.8
points overall** (92.7% -> 94.5%). Two independent measurements now say context
width is not where attribution accuracy is won.

**THE COMPARISON WAS THE WRONG WAY UP.** That paper states plainly that systems
on this benchmark access "the gold-labelled character list both at training and
evaluation time", and calls the setting "slightly unrealistic". So 0.906 and
0.945 alike are measured with the roster handed over — and 1.2 measured that
the roster is precisely the half we fail at, holding the right name 85% of the
time while the model picks it 29.9%.

The one PDNC number published END TO END, where the system builds its own
character list, is **BookNLP-OG at 0.40** (arXiv 2307.03734, Table 3).

| system | PDNC accuracy | builds its own roster |
|---|---|---|
| BookNLP-OG | 0.40 | **yes** |
| **ours, w3200** | **0.656** | **yes** |
| BookNLP+ (coref mentions matched to the gold list) | 0.78 | no |
| Llama-3 8b, gold alias map in the prompt | 0.906 | no |
| ModernBERT joint scoring, gold list at train and test | 0.945 | no |

**We are not 25 points behind the state of the art; we are 25 points above the
only comparable published result.** Every figure this document has treated as a
target is measured on a different task. `external_comparability.json` now
records which is which, and the honest sentence is that no published number
exists for the setting this project actually runs, apart from BookNLP-OG's.

**What survives as an actionable lead.** One method effect in that paper is not
about the oracle: **coreference-derived candidate mentions beat alias-only
candidates by +12 points on NON-EXPLICIT quotes**, and the 0.40 -> 0.78 jump
between BookNLP-OG and BookNLP+ is the same intervention measured end to end
against filtered. That is a candidate-SET change, not a context or prompt
change, and it points at exactly what
[[attribution_selection_not_recall]] measured here: supply is not the problem,
selection is. It is the first externally-supported lead this goal has had that
is not already known to fail.

#### Restricting the candidate set: 74 names to 8, for 7.3 points of recall — 2026-09-06

The surviving lead from that comparison is a candidate-SET change, so the first
question is what narrowing COSTS. A speaker who falls out of the set cannot be
recovered by better selection, and that ceiling is measurable offline without
spending a single LLM call:

| rule | median candidates | recall |
|---|---|---|
| full roster (what runs today) | 74 | 100.0% |
| named anywhere in the book | 61 | 100.0% |
| **named in this quote's own context** | **8** | **92.7%** |

A **9x** reduction in the choice space for **7.3 points** of recall. The roster
carries 74 characters where only 27 ever speak, so most of what is being
offered is people who are never the answer.

**The threshold is registered before the run.** Today's arm reads 0.656 over
these 2,494 rows with all 74 candidates offered. The restricted run only wins
if it picks correctly on more than **70.7%** of the rows it retains — that is
0.656 divided by the 92.7% recall, and it is what the comparison must beat to
mean anything.

**This does not predict that selection improves.** Recall is a ceiling, not a
forecast: a smaller list with the answer still in it is a necessary condition
for the intervention to work and not a sufficient one. What makes it worth
running is that [[attribution_selection_not_recall]] already measured the
failure as selection rather than supply — the roster holds the right name and
the model does not pick it — and this is the only lever the literature credits
that we have not tried.

**A first version of this measurement reported 7.3 points as 84.5**, because it
keyed alias groups on `group[0]`, which `roster_lines`' own docstring warns is
NOT the canonical name — so `expected_speaker` never matched and the rule
looked unusable. It was reported as a dead end before it was checked against
the resolution the pipeline actually uses. [[Rule 21]] again, and the cheapest
possible instance of it: the correct number was one function call away.

**Evidence** — `candidate_restriction.json`.

#### An unanswered row is not a wrong one, and it was hiding the rank effect — 2026-09-06

The rank ladder was read from raw accuracy, which scores a row the model left
blank as a row it got wrong. Between 26 and 52 of 383 rows per run are blank,
and separating the two changes both the size and the stability of the effect:

| rank | seed | Δ raw | blanks | Δ conditional |
|---|---|---|---|---|
| r8 | 20260904 | +2.1 | 26 | +1.2 |
| r8 | 20260905 | +1.3 | 30 | +1.0 |
| r8 | 20260906 | −0.5 | 30 | −1.0 |
| r16 | 20260904 | +1.3 | 43 | +3.0 |
| r16 | 20260905 | +4.2 | 29 | +3.9 |
| r16 | 20260906 | +2.1 | 36 | +2.8 |
| r32 | 20260904 | +4.2 | 52 | **+7.9** |

**The seed sensitivity was mostly compliance noise.** r16 reads +1.3 / +4.2 /
+2.1 raw — a three-point swing that looked like instability and prompted a
third seed. Conditionally it reads **+3.0 / +3.9 / +2.8**, a third of the
spread, from the same three runs. A dose-response also appears that the raw
numbers do not show: r8 about 0, r16 about +3, r32 about +8.

**And the r32-vs-r16 comparison changes verdict.** On the shared seed:

    raw, blanks scored wrong        +26/-15   +2.87 pts   p = 0.117
    rows both models answered       +24/-10   +4.29 pts   p = 0.024

**The obvious confound was tested and does not hold.** If r32 were declining
the hard rows, conditioning would flatter it — but the base model scores
**50.0%** on the 14 rows r32 left blank against **48.6%** across all 383, so
they are of average difficulty. r16 scored 35.7% on them, so r32 is skipping
rows r16 mostly got wrong anyway.

So rank 32 is better at attribution AND worse at answering, and pooling the two
into one number cost the comparison its significance. **r32 remains a single
seed**; the ordering is suggestive, not settled. The 52 blanks (13.6%) are a
decoding or prompt-format defect with its own fix, and are the same class of
thing the artifact guard now refuses to record as a score.

**Evidence** — `distill_eval__rank-seed-control-{r8,r16,r32}-seed*.json`.

**Evidence** — `external_comparability.json`; arXiv 2608.02359, 2307.03734,
2406.11380.

**Evidence** — `two_stage_attribution_w8000.json`,
`two_stage_attribution_w16000.json`, both paired against
`two_stage_attribution_w3200.json`.


#### A refinement layer was tried on that gap. All three constraints lose.

DiLA (KDD '26) proposes LLM-proposes-then-constraint-repairs, and the shape
fits: every error above is a pick the roster already contained.
`constraint_refine.py` tests three constraints, each applied **alone** and
paired against the model's own output on identical rows — a pass with
interacting rules that improved the total would not say which rule earned it.

| constraint | changed | accuracy | fixed / broke | McNemar |
|---|---|---|---|---|
| baseline (the model) | — | **65.6%** | — | — |
| roster repair | 9 | 65.8% | 4 / 0 | 0.125 |
| alternation | 815 | 54.3% | 190 / 472 | 1.3e-28 |
| adjacency, last 120 chars | 863 | 49.9% | 85 / 478 | 2.2e-67 |
| adjacency, last 400 chars | 1734 | 34.1% | 167 / 953 | 4.1e-134 |
| adjacency, full 3200 | 2258 | **17.8%** | 135 / 1327 | 2.0e-246 |

**The most useful number here is 49.9%.** That is the best hand-rolled
proximity baseline — take the roster character named nearest before the quote —
and the model beats it by **15.7 points**. Whatever the model is doing, it is
not nearest-mention matching, and the 34.4% selection gap will not be closed by
positional rules. This is evidence *for* the arm, arrived at while trying to
improve it.

**Alternation fails for a measurable reason**: the model gives consecutive
quotes the same speaker 1,010 times and is right on **53.9%** of them. These
novels have long single-speaker runs, so the rule overwrites a majority-correct
decision.

**Roster repair is free but unproven.** Only 19 predictions fall outside the
roster at all — all misspellings, `MR. DARYY` for `MR. DARCY` — and repairing
them to the nearest roster member fixed 4 and broke 0. Never harmful, worth
0.2 points, and at n=9 changes not significant. Worth wiring in as hygiene, not
as a result.

**What this does not close.** Hand-specified constraints lose; it says nothing
about learned or soft ones, which is what DiLA actually builds. The finding is
narrower and firmer: the selection gap is not positional.

**The first version of the adjacency rule fired 15 times in 2,494 rows** — it
required exactly one roster name in `prev_context`, which is 3,200 characters
and typically holds four or five. Reporting "no separation" on 15 rows would
have been a statement about the rule's rarity dressed as a result.

#### HALF THE LIGHT-NOVEL GOLD WAS MISSING FROM ALMOST EVERY RUN — 2026-09-06

The four annotated Japanese light novels hold 793 gold rows and **`local_series_0103`
is 396 of them**. It appears in **4 of 85** artifacts:

| book | gold rows | artifacts it appears in |
|---|---:|---:|
| `local_series_0103` | **396** | **4** |
| `local_series_053` | 162 | 63 |
| `local_series_0016` | 136 | 62 |
| `local_tag_04` | 99 | 74 |

Every one of the 54 three-book artifacts omits the same book. Only three cover
all four, and all three are from 2026-08-23.

**So the per-book tables, the adapter rankings and the "Qwen3.8 adapters are a
null" verdict were computed on half the corpus** — and on the harder half.
`local_series_0103`'s base arm reads **89.1%** against 68-75% for the other three, so
adding it raises any pooled figure for reasons that have nothing to do with
method, and a table mixing three-book and four-book artifacts is comparing two
corpora rather than two methods.

A three-book artifact is not invalid; it measured what it measured. The defect
is reading it as a light-novel result, which is a claim about the corpus rather
than about the file.

**The equal-coverage fix has taken.** All three in-flight cloud runs pass
`--books local_series_0103 local_tag_04 local_series_0016 local_series_053`, so results from here
are on the full set. They will not be comparable to the 54 historical ones.

**What this makes a backlog item, and what it does not.** Re-running all ~50
adapters is not worth it - most were exploratory arms nobody will act on. What
should be re-run at four books is the handful current conclusions rest on: the
`nf4_speaker_longcontext_tophalf` family and whichever rank settles out of the
seed comparison. Until then, **this goal's per-book target is measured against
three books**, and two of four clearing 75% is a statement about those three.

**Evidence** — `light_novel_coverage.json`, which reports coverage and
deliberately no accuracy: a table pairing the two corpora is the error the
audit exists to surface.

**Target — every book ≥ 75% on the local model.** Two of four already clear it;
local_series_053 needs +5.9 and local_series_0016 +2.1.

#### local_tag_04's row is measured on a CORRUPT source and is not comparable

Found 2026-08-19. The `local_tag_04` text every arm in that row read holds **6,662
U+FFFD replacement characters** (1.4% of the file, against a 0.5% gate) and
**zero quote marks of any kind** — the encoding damage removed them. The book
was being attributed with the single strongest dialogue cue absent from the
page.

Re-extracted from the user's own EPUB it comes back with **0 replacement
characters and 1,375 spoken spans**, and on that clean text it attributes
*better than any other book in the corpus*: 11.1% of dialogue left with the
narrator, 97.1% token recall.

So 81.5% is not local_tag_04's accuracy. It is the accuracy of a method reading a
damaged copy, and the direction of the error is known (the clean text is
easier) but its size is not. **32 artifacts** rest on the corrupt file. Until
they are replayed, treat this row as withdrawn rather than as evidence either
way, and do not average it into a cross-book claim.

**Why not higher.** Setting it at 90% would be asking for something nothing has
reached on any book by any method.

**The honest caveat.** Median across all 616 arms is 46–67% depending on the
book. The best arm is not the shipped arm, and the spread between books (69.1
to 84.4 on the same method) is larger than the spread between most methods.
Book identity dominates — some novels are simply harder than others, and a
result from one book does not transfer to the next.

#### These numbers are measured on the HARD SUBSET, and understate real accuracy

The light-novel gold says how it was drawn: *"Sampled uniformly from spoken,
**non-deterministic**, textually unique segments."* Lines the deterministic
namer already resolves — the ordinary `"…," said Haruhiro` case — were
**excluded before sampling**. Every light-novel accuracy in this document is
therefore conditional on *the line being hard enough that the cheap path
failed*, not on a representative page of the book.

The PDNC evaluation does not filter that way: it takes `entries[:limit]`
straight off the fixture. Which is why the same base model, on human-annotated
gold, scores far higher there:

| set | gold labelled by | sampling | base model |
|---|---|---|---|
| PDNC Pride and Prejudice | humans (published corpus) | first N, unfiltered | **80.5%** |
| PDNC The Awakening | humans | first N, unfiltered | **86.0%** |
| PDNC The Sign of the Four | humans | first N, unfiltered | **80.5%** |
| four light novels | two frontier models | hard subset only | 46–67% median |

**Do not read that gap as genre difficulty, and do not read it as the
LLM-judged gold being wrong.** It is mostly the sampling. Comparing a
hard-subset score against a whole-population score and concluding anything
about the books, the judges, or the language is the exact error this table
exists to prevent.

Two consequences worth keeping straight:

- **Real-world accuracy on a whole book is higher than goal 1.1's numbers**,
  because most lines never reach the LLM at all. What 1.1 measures is the part
  that does.
- The one comparison that *is* clean: BookNLP, the field-standard tool, scores
  **54.2%** on PDNC Pride and Prejudice (n=1226) under this harness. That is a
  ruler from outside this project, on human gold.
- **The three PDNC books in the table above are the top third of the corpus**
  (ranks #2, #8 and #9 of 28 — see 1.3). Across the 25 novels nothing here has
  ever looked at, the same base model scores **71.0%**, not 80.5–86.0%. Quote
  those three as evidence of what PDNC can look like, never as PDNC's typical
  difficulty.

**Before any cross-set comparison, harmonise the sampling.** Running every
method on every book — which is worth doing — will produce nonsense if a hard
subset is scored against a full set.

---

#### The four-book adapter campaign, one harness, three models — 2026-09-11/12

The 2026-08-24 entry above ends with the adapter "not yet measured on local_tag_04,
local_series_0016 or local_series_053 under the same harness". It now has been, along
with every other adapter a current conclusion rests on. Between 2026-09-09
and 2026-09-12 four rented GPUs ran **29 paired evaluations** on the full
four-book gold (768 rows, equal coverage, the 2026-09-06 fix), all under one
instrument: `lora_serving_eval_schema_checked_batch1_20260910.py` — llama.cpp
`build-20260823b`, Q4_K_M base + f16 LoRA, batch 1, temperature 0, a JSON-schema
grammar on the response, the base and LoRA arms sharing one server and
differing only by adapter scale. Artifacts are the
`lora_serving_eval__*-schema-checked-20260911.json` files in
`ab_test_runtime/experiments/`; each carries the four gold sha256s it was scored
against. The two `*-gold-verified-20260910` Gemma files are the earlier
gold-verified harness (its base arm reads 48.3 / 50.7 rather than 45.4 on the
same books) and are listed separately for that reason.

**Per-book accuracy, LoRA arm, hard subset** (base arm in the first row of each
model; every adapter below it shares that base run):

| model / adapter | pooled | local_series_0103 | local_tag_04 | local_series_0016 | owari3 |
|---|---:|---:|---:|---:|---:|
| **Qwen3-14B** base | 44.3 | 53.8 | 53.4 | 37.6 | 22.2 |
| mixed (Aug-3 LN+PDNC, 2 ep) seed 1 / seed 2 | 58.3 / **59.2** | 74.0 / 73.5 | 59.1 / 62.5 | 48.9 / 54.1 | 28.4 / 27.8 |
| longcontext | 55.1 | 68.1 | 61.4 | 49.6 | 25.3 |
| PDNC-only r16 / r32 | 53.8 / 53.4 | 68.3 / 68.8 | 54.5 / 58.0 | 48.9 / 42.1 | 22.8 / 23.5 |
| hardcases | 50.9 | 63.1 | 55.7 | 43.6 | 25.3 |
| **Gemma4-12B (QAT)** base | 45.4 | 54.0 | 53.4 | 39.1 | 25.9 |
| author-balanced r8 seed 1 / seed 2 | 56.6 / 53.3 | 67.3 / 63.6 | 60.2 / 56.8 | 52.6 / 47.4 | 32.7 / 31.5 |
| author-balanced r16 | 55.7 | 68.6 | 59.1 | 46.6 | 30.9 |
| author-balanced r32 lr1e-4 seed 1 / seed 2 | 54.0 / 55.1 | 62.9 / 64.7 | 60.2 / 58.0 | 53.4 / 50.4 | 30.2 / 34.6 |
| author+task4k 50:50 blend r8 | 57.0 | 69.9 | 54.5 | 54.1 | 30.2 |
| task4k single-entry, Sep-10 recipe | 55.9 | 68.1 | 58.0 | 54.9 | 26.5 |
| task4k single-entry, Sep-9 recipe | 50.8 | 59.7 | 52.3 | 50.4 | 29.0 |
| mixed-r16 (single task4k + 3 sets) seed 1 / seed 2 | 52.0 / 55.6 | 62.6 / 67.5 | 58.0 / 58.0 | 43.6 / 49.6 | 30.2 / 30.9 |
| longcontext / hardcases | 47.0 / 49.6 | 51.9 / 56.6 | 53.4 / 55.7 | 45.9 / 45.1 | 32.7 / 33.3 |
| *gold-verified harness:* real-multin / QAT-multin | 57.6 / 57.6 | 67.0 / 67.3 | 58.0 / 58.0 | 56.4 / 52.6 | 35.8 / 38.3 |
| **Muse-Glimmer-30B (UD-Q3_K_XL)** base, reasoning high / low | 55.6 / 54.2 | 58.7 / 58.4 | 59.1 / 56.8 | 54.1 / 49.6 | 47.5 / 46.3 |
| longcontext (Sep-9 trainer) | **62.2** | 70.6 | **67.0** | **56.4** | **44.4** |
| task4k multi-entry, template-fixed | 61.6 | 73.0 | 67.0 | 51.1 | 40.1 |
| mixed, template-fixed | 59.9 | 69.1 | 62.5 | 51.9 | 43.2 |
| hardcases, template-fixed | 53.9 | 65.5 | 62.5 | 44.4 | 29.6 |
| longcontext, template-fixed (258 LoRA rows unanswered) | 42.3 | 55.3 | 38.6 | 30.1 | 23.5 |

Sign test on shared rows: every paired gain of 5.3 points or more has
p ≤ 2.5e-4; Gemma hardcases (+4.2) is p = 2.7e-3, Gemma longcontext (+1.6)
p = 0.30, and Muse hardcases (−0.3, +76/−78) is a null. The strict view — shared answered
rows only, `app/experiments/strict_shared_report.py` — moves no pooled figure
by more than 0.3 points except Muse longcontext-tplfix, where dropping its 258
unanswered rows turns −11.8 into +64/−23 on the 510 that remain: the adapter
answers well when it answers, and fails to answer a third of the time.

**What the numbers say, kept apart from what they measure:**

- **No book reaches 75% on this harness.** The best per-book figures are
  local_series_0103 74.0 (Qwen mixed), local_tag_04 67.0 (Muse), local_series_0016 56.4 (Muse
  longcontext, Gemma real-multin), local_series_053 44.4 (Muse longcontext).
  The "two of four already clear it" line in this goal's target rests on the
  three-book roster-batched arms from before 2026-09-06. On this instrument
  the base models read **53.8–58.7** on local_series_0103; in `results_index.csv` the
  earlier local_series_0103 base arms read 64.4–68.8 (n=385, the 2026-08-23 gold) and
  one local run 79.7. (The 2026-09-06 coverage note above says local_series_0103's
  base arm "reads 89.1%"; no artifact in the index carries that number for a
  base arm — the only 89.1 in this document is the PDNC adapter in 1.3, and
  the note appears to have picked it up by mistake. Treat that sentence as
  unsupported.) The gold changed too — 385 scoreable rows then, 396 now — so
  the 10–15 point drop is some mix of harness and gold, and nobody has yet
  run the *shipped* attribution path on the current four-book gold to say
  which instrument is closer to what a listener gets. Until that is done, the
  target line is a claim about the old instrument, and this table is a claim
  about the new one. Neither should be quoted as the other.
- **Seed spread is 1–4 points, and it is not the same for every model.** Two
  seeds of the same recipe: Qwen mixed 58.3 / 59.2 (0.9 apart), Gemma
  author-r8 56.6 / 53.3 (3.3), Gemma mixed-r16 52.0 / 55.6 (3.6), Gemma
  author-r32 54.0 / 55.1 (1.1). A single-seed difference under ~3.5 points
  between two Gemma adapters is inside seed noise, which puts Gemma's
  task4k / hardcases / longcontext / author ordering within noise of one
  another. Qwen's two seeds are tight enough that its adapters can be ranked.
- **Recipe beat data-shape on Gemma.** task4k trained on the Sep-9 recipe
  scores 50.8; the identical single-entry file on the Sep-10 recipe (max_len
  4096, no warmup) scores 55.9. Multi-entry rows (real-multin, 57.6 on the
  gold-verified harness) are 1.7 above single-entry — inside seed spread — so
  "multi-entry helps" is not separable from "the recipe changed" on this data.
- **Muse has the highest absolute accuracy and the smallest adapter lift.**
  Its base arm is 10 points above the other two untuned (55.6 vs 44.3 / 45.4);
  its best adapter adds +6.6, Qwen's adds +15.0. Which model "is best"
  depends on whether the question is the shipped pipeline (Muse, 62.2) or
  what the adapter contributes (Qwen). It is also a 30B model served at Q3 on
  a 16 GB card at 26.8 tok/s locally, where Qwen3-14B Q4 runs at ~32.
- **The "mixed" adapters were three different datasets.** Qwen's is the
  2026-08-03 light-novel + PDNC set (29 files, 2 epochs, 2048 ctx); Gemma's is
  single-entry task4k + longcontext + hardcases + author-balanced; Muse's is
  multi-entry task4k + the same three. A same-data, same-recipe run of all
  three (19,180 rows, 1 epoch, r16, 4096 ctx, one trainer script) was queued
  2026-09-12 and is not in this table.

**Three Muse artifacts are in the directory and cannot be scored**, each with
an ARM_INVALID sidecar beside it saying why (the same convention as the
2026-09-01 contract-arm invalidation). Sep-9 task4k and Sep-9 hardcases
returned `{"n": 0, ...}]` — no leading `[` — on all 768 LoRA rows: the
pre-fix Muse trainer labelled the answer without the template's
` to=user<|message|>` header, and the schema grammar does *not* force the
bracket (an earlier note in memory said it did; measured 2026-09-12, it does
not). Sep-9 longcontext escaped this and is the 62.2 above. Template-fixed
author-balanced drew an HTTP 500 "output does not match the expected
peg-native format" from llama-server on every LoRA request — llama.cpp's Muse
parser, not the adapter's answers. All three keep a valid base arm.

**One instrument defect, fixed for the next campaign, not this one.** The two
base-arm rows unanswered in every Gemma and Qwen run (`local_series_0103-00194`,
`local_series_053-02689`) were a window where one spoken line came back
`NARRATOR`, the validator rejected the whole response, and the harness
recorded every gold row in the window as failed — including the lines the
model got right. PR #535 scores such a window row by row and leaves only the
rejected line unanswered. It changes the harness fingerprint, so it was held
back until this table was complete rather than mixing two instruments in it.

#### The shipped path on the same gold: the gap between instruments is the window — 2026-09-12

The entry above ends with "nobody has yet run the *shipped* attribution path
on the current four-book gold to say which instrument is closer to what a
listener gets." It has now been run, locally, on the RX 9070 XT, and the
question of what separates the two instruments has an answer.

Three runs, one server, one adapter, the same four gold files (same sha256s as
the campaign table): `/usr/bin/llama-server` serving the same
`Qwen3-14B-Q4_K_M.gguf` bytes as the cloud evals, `adapter_mixed.gguf` (the
Qwen "mixed" seed-1 adapter, 58.3 pooled in the table above), temperature 0,
reasoning budget 0, the base and LoRA arms toggling the adapter on one server.
The harness is the in-repo `lora_serving_eval.py`, which drives the app's own
attribution code — **no JSON-schema grammar** — and its `--batch-size` is the
number of segmented entries per request, i.e. the window the model sees.
Batch 25 is the shipped configuration. Batch 1 is the cloud harness's window
with the grammar removed, so the two runs together separate the window from
the grammar. Artifacts:
`lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch25-20260912.json`
and `lora_serving_eval__qwen3-14b-mixed-local-9070xt-inrepo-batch1-20260912.json`.

| harness | window | grammar | base | mixed adapter | paired lift |
|---|---:|---|---:|---:|---:|
| in-repo, **shipped path** | 25 entries | none | **60.9** | **68.8** | +7.8 (+126/−66, p = 1.8e-5) |
| in-repo | 1 entry | none | 45.7 | 59.5 | +13.8 (+132/−26, p = 2.8e-18) |
| cloud, schema-checked (table above) | 1 entry | JSON schema | 44.3 | 58.3 | +14.0 |

Per book, shipped path (base / adapter): local_series_0103 72.7 / **82.6**, local_tag_04
65.9 / 65.9, local_series_0016 54.9 / 69.2, local_series_053 35.2 / 37.0. At batch 1
the same server reads local_series_0103 53.8 / 74.5, local_tag_04 53.4 / 58.0, local_series_0016
42.1 / 51.9, local_series_053 25.3 / 30.9. Against the cloud run that is
identical on local_series_0103's base arm (53.8 both) and within 1.1 points on
local_tag_04, while local_series_0016 and local_series_053 read 2.5–4.5 points higher
locally on both arms — the two books where the grammar, the llama.cpp build
or the harness differ enough to show.

**What the numbers say, kept apart from what they measure:**

- **The 16-point gap between the campaign table and the shipped product is
  window context, not the grammar.** Measured: shrinking the window from 25
  entries to 1 costs the base arm 15.2 points and the adapter 9.3; the
  grammar on top of that costs 1.2–1.4 more, inside what a different
  llama.cpp build and harness could account for. Every figure in the campaign
  table is a claim about a model shown one line with prev/next context, which
  the product never does. The table's *ordering* of adapters is unaffected
  by this — every adapter there was scored on the same window — but its
  absolute figures should not be quoted as what a listener gets.
- **The adapter's lift shrinks when it has context.** +13.8 at batch 1,
  +7.8 at batch 25. An inference, offered as one: part of what the adapter
  learned is to compensate for a missing window, so the single-line harness
  makes every adapter look larger than it is in the product. It is still a
  real lift on the shipped path, and on the shipped path local_series_0103 with the
  adapter is the first book to clear 75 on the current gold. That is one of
  four; the target line's "two of four" still rests on the old gold.
- **The shipped window has its own failure mode.** At batch 25 the harness
  hit `max_tokens=2000` truncations on local_series_0016 and local_series_053 and
  left 24 base / 27 LoRA rows unanswered across the four books, against
  9 / 6 at batch 1; the strict shared-row view (727 rows) reads 63.3 / 71.5,
  the same +8.2. local_series_053 took 1,593 s for its base arm at batch 25
  — the whole batch-1 run of all four books took 13 minutes, the batch-25 run
  99. Long windows on a hard book cost retries as well as accuracy.
- **This does not change which model to ship.** One model, one adapter,
  one seed on the shipped path; nothing here ranks Qwen against Gemma or
  Muse at batch 25. It says only that the campaign harness under-reads the
  product by roughly 15 points on the base arm and 9 on the adapter, and
  that the correction is the window, so a batch-25 rerun of the campaign's
  top adapters is the comparison that would settle the ranking for the
  product rather than for the harness.

### 1.2 Close the selection gap

> **What this is.** Before deciding who spoke, the app assembles a shortlist of
> plausible characters. Two separate things can go wrong: the right name might
> not be on the shortlist at all, or it might be there and get passed over.
> This measures the second.
>
> **Why it matters.** It tells us where the real problem is. The shortlist
> contains the correct name **85%** of the time, but the app only picks it
> **29.9%** of the time. So the information is already sitting in front of it in
> the overwhelming majority of cases — and it looks straight past it. That is a
> very different problem from not knowing, and it needs a very different fix.
>
> **Why 50% is reachable.** We are not asking for new information, new models,
> or more reading. The answer is already present. Getting from "picks it 3 times
> in 10" to "picks it 5 times in 10", when the answer is on the page 8.5 times
> in 10, is closing a gap rather than inventing an ability. This is the single
> biggest known opportunity in the app.

**Metric** — of lines where the correct speaker is present in the candidate
roster, the percent where the model picks it.
**Probe** — see memory `attribution_selection_not_recall`.
**Current** — re-measured 2026-08-08 on the shipped **qwen3-14b**
(`selection_gap_recheck.py`, the `closed_set` open-roster arm, 793 rows across four books).
**MET.**

| | qwen3.5-9b (this goal's original basis) | qwen3-14b (shipped) |
|---|---|---|
| roster recall | 85.0% | **91.6%** |
| selection | **29.9%** | **62.9%** |

| book | recall | selection | n |
|---|---|---|---|
| local_series_0103 | 95.2% | 65.3% | 396 |
| local_tag_04 | 89.9% | 73.0% | 99 |
| local_series_0016 | 84.6% | 60.9% | 136 |
| local_series_053 | 89.5% | 52.4% | 162 |

**Target — selection ≥ 50% with roster recall held at ≥ 85%. MET: 62.9% at
91.6% recall, and every individual book clears 50% as well.**

#### The English measurement, where recall is not a factor at all

Measured 2026-08-19 on three PDNC books — Pride and Prejudice, The Awakening,
The Sign of the Four — 2,494 quotes, qwen3-14b, one request per quote with the
cast supplied (`two_stage_attribution_full.json`, rescored by
`two_stage_selection_gap.py` into `two_stage_selection_gap.json`).

**Roster recall was 100%: the correct speaker was in the supplied cast on
2,494 of 2,494 rows.** So every one of the **1,134** wrong answers was a wrong
choice, and this goal's metric is the whole of the error here.

| quote type | n | wrong | |
|---|---|---|---|
| Anaphoric | 723 | 277 | 38.3% |
| **Explicit** | 543 | 256 | **47.1%** |
| Implicit | 1,228 | 601 | 48.9% |

**Explicit quotes are the ones where the text names the speaker**, and they are
the second-worst bucket — worse than Anaphoric, where the speaker is only
referred to by a pronoun. A method that misses nearly half the cases the text
answers outright is not making a hard judgement badly; something more basic is
wrong, and that contrast is the thing to chase rather than the 54.5% headline.

**Read the artifact's `in_candidates` field with care.** It records `false` on
2,250 of those 2,494 rows, which inverts the finding above. That is a harness
bug, fixed 2026-08-20: the run passed the roster display lines
(`MRS. BENNET [also: BENNET]`) where an exact membership test was applied, so
every character with an alias read as absent. `manifest` now refuses a
decorated candidate list rather than computing the field wrongly, and the
recomputation above expands each line into the names it stands for. The 84
other artifacts in this directory pass plain candidate lists and are unaffected.

**The gap was the model, not the method.** 29.9% was measured on qwen3.5-9b,
which a later six-model comparison put ~17 points behind the shipped model on
this task; the true difference here is 33 points. Selection is stable across
backends — the same book varies by 3.1 points (local_series_0103) and 5.0 (local_series_0016)
across four and five runs — so this is not one lucky artifact.

Nothing was built to close this. The goal was written around a number from a
model that does not ship, and the warning to re-measure before spending
anything on it was correct: the entire 55-point gap it described was 29
points of weaker model.

The four rejected approaches in the table below were therefore tested against
a deficit that mostly was not there on the shipped model. That does not
resurrect them — they were measured and they failed — but it does mean the
premise they were attacking has changed, and local_series_053 at 52.4% is now
the only book near the line.

> **CAUTION: these figures were measured on a model that is not the one that
> ships.** The 147-line random gold set behind them has `source_run`
> **qwen3.5-9b**, and a six-model comparison on the same frozen harness later
> showed that model to be the *weakest selector tested*:
>
> | model | open | closed-6 | oracle |
> |---|---|---|---|
> | **qwen/qwen3-14b** (production) | 48.3% | 36.7% | **66.0%** |
> | ministral-3-14b | 47.6% | 41.5% | 61.2% |
> | phi-4 | 45.6% | 32.7% | 59.2% |
> | **qwen3.5-9b** (source of 29.9%) | 35.4% | 34.7% | **49.0%** |
>
> The 49% "conditional ceiling" this goal was written against is a property of
> **qwen3.5-9b, not of the task**. The production model reaches 66.0% on the
> same measurement.
>
> To be exact: 29.9% is end-to-end pipeline selection and 66.0% is conditional
> selection given an oracle set, so they are not the same number and one does
> not replace the other. But the *framing* — "the answer is present and the
> model looks past it" — was calibrated on a model 17 points worse at exactly
> that.
>
> **That re-measurement was done on 2026-08-08 and closed the goal:** selection
> is 62.9% on qwen3-14b at 91.6% roster recall. The warning is kept because it
> was correct — the entire gap this goal was built around was a weaker model —
> but it is no longer an instruction. Nothing here needs re-measuring.

**Why this and not more context.** Two independent measurements say supply is
not the constraint. Feeding the model more of the book is treating the wrong
problem, and has been tried.

#### What has already been tried, with numbers

Recorded here because this knowledge lived in ~30 scattered artifacts, and on
2026-08-06 that cost a session in which three already-rejected ideas were
proposed as if new. **Read this before proposing a fix for the selection gap.**

| approach | result | verdict |
|---|---|---|
| widen attribution context (w1→w4) | +10.0 local_series_0103 (4 repeats), +3.0 local_tag_04, **−5.0 local_series_0016**, 0.0 owari | book-dependent, not a fix |
| route per book | leave-one-out router **56.5%** vs fixed **57.2%** | **worse than picking one setting** |
| constrain decoding to the roster (GBNF) | open arm: 0.0, −1.0, −1.4, −1.2 | no gain where it matters |
| shrink candidate set to 6 | +1.8 local_series_0103, **−6.1 local_tag_04, −12.5 local_series_0016, −4.9 owari** | loses the right name |
| oracle candidate set | +10 to +18 everywhere | not achievable; it needs the answer |

The shape of it: **`closed-oracle` wins big and `closed-6` loses**, and the only
difference is whether the shortlist contains the right name. Constraining the
model is not the lever. Whether the answer is *in the list* is.

**Routing deserves its own warning.** Every routing gain quoted before
`realizable_router` was fitted — the best arm per book read off the results
afterwards. When the choice must be made without seeing the held-out book, the
router wins 4 families, loses 5, ties 6, and lands **below** a fixed setting.
An oracle-routed number is not an achievable number.

#### The one lever positive on all four tested books — and only four

**Scope first, because the result is easy to overstate and was.** This ran on
local_series_0103, local_tag_04, local_series_0016 and local_series_053. All four are Japanese light
novels **in English translation** — one genre, one language, one translation
pipeline. It has never run on the three PDNC public-domain English novels, on
the Chinese WP/JY sets, or on any Japanese-language text. Read every number
below as "four books of one kind", not "every book".

`roster_quality` varied the roster instead of the model. Adding the names
`build_roster` missed beats the generated roster on all four, and beats a
*perfect* roster too:

| book | generated | augmented | gold |
|---|---|---|---|
| local_series_0103 | 59.7 | **63.6** | 61.6 |
| local_tag_04 | 67.4 | **71.7** | 69.6 |
| local_series_0016 | 48.9 | **51.9** | 48.9 |
| local_series_053 | 40.7 | **45.1** | 42.6 |

**+3.0 to +4.4, same direction every time** — the only intervention measured so
far with no book that it hurts. The experiment pre-registered this reading:
*"augmented >> generated → roster extraction is worth fixing, and the size of
the effect is the prize."*

The misses are not walk-on parts: ten characters across four books that
`build_roster` never found, including HITOGAMI with 9 lines in local_series_0016 and
OUGI with 10 in local_series_053.

The `inflated` arm — a gold roster plus twenty decoys — is the guard rail:
30.9% on local_series_053 against 40.7% generated. **Adding names is only safe
when they are real.** A recall fix that pads the list will lose more than it
gains.

**So the next move on 1.2 is `build_roster` in `three_pass_generate.py`, not a
prompt, a constraint, or a router — but see the scope note first.**

#### Before acting on it: widen the book set

The cheapest way to find out whether this generalises is to run the same
experiment on PDNC. It is not blocked by missing data:

- PDNC ships its own curated roster (74 names for Pride and Prejudice), which
  is what the `gold` arm needs, and from a published annotated corpus rather
  than this project's own judging.
- Its gold sets are LARGER than the light novels': 1270 / 640 / 584 rows
  against 396 / 162 / 136 / 99.
- **PDNC contamination does not apply here.** That contamination concerns the
  distilled adapter's training set. `roster_quality` trains nothing; it runs
  the base model and varies only the roster at inference. Nothing is fitted, so
  held-out status is irrelevant to this particular experiment.

**What it actually costs** — corrected after reading the script's data
dependencies rather than guessing at them, having first written "an afternoon"
here without checking:

1. **A three-pass checkpoint per book. This is the real cost.**
   `roster_quality` reads `segmented` and `named` from a prior pipeline run
   (`matrix_20260725-115148/<model>/<book>/result.json.threepass_checkpoint.json`).
   Only six light novels have one. The PDNC books have never been through the
   pipeline, so each needs a **GPU segmentation run first** — local_series_0016's single
   pass took 80 minutes at 45 chunks, and Pride and Prejudice is a longer book.
   Budget hours per novel, not minutes.
2. **Source text** must be placed where the script expects it; the matrix
   `inputs/` directory holds only the eight light novels.
3. **`roster_additions` does not exist in PDNC gold.** The light novels carry a
   hand-curated list of names the judges found missing; PDNC instead carries a
   `roster` of 74 curated names. So `additions` becomes `roster - generated`,
   which is arguably a cleaner definition — derived from a published corpus
   rather than from this project's own judging.
4. The hardcoded four-book decoy pool needs widening. This part *is* trivial;
   it was the only part visible without reading the data flow.

Chinese (WP/JY) would need more work: those sets use a different structure
(`dataset`/`results` rather than `entries`). No Japanese-language attribution
gold exists at all — the light novels are Japanese-origin but English text.

If roster augmentation holds on three English public-domain novels of a
different century and genre, it is a real finding and goal 1.3 gains evidence
at the same time. If it does not, then it was a property of translated light
novels and the whole recommendation changes.

#### Still open

`candidates.py` exists, states its own plan — *"an upper bound on recall;
ablate afterwards to find the smallest reliable set"* — and has no artifact.
The size-versus-recall curve it proposed was never run. Given `closed-6` fails
by losing the right name and `closed-oracle` wins by keeping it, that curve is
the one measurement that would say whether a small, honest candidate set is
reachable at all.

#### The selection gap is not a cue-parsing failure — a registered null (2026-09-13)

Borrowing the shape of grammar-book-guided probing (Li et al., LREC 2026:
models pass "which sentence shows this rule" and fail minimal pairs), the
2,494 rows of `two_stage_attribution_w3200.json` (roster recall 100%, so every
error is a selection) were stratified by the cue a reader would use
(`selection_cue_probe.py`):

| cue | n | accuracy |
|---|---:|---:|
| tag names the speaker | 453 | 63.8% |
| tag with pronoun only | 236 | 67.4% |
| no tag detected | 1,805 | 65.9% |
| another roster name inside the quote (addressee) | 845 | 69.1% |
| nearest roster mention is the speaker | 850 | 66.6% |
| nearest mention is someone else | 1,644 | 65.1% |

No cue class falls toward chance; all sit in 62–71%. Of the 857 wrong picks,
6.0% named the addressee and 14.6% the nearest other mention — 79% are
neither classic confusion. What does separate is how much the true speaker
talks: the top two speakers of a book are attributed at 74.5% (n=1,281),
everyone else at 54–60% (n=1,213), and 55% of wrong picks name a more
frequent speaker than the right one. Two readings fit — a prior toward the
frequent names, or major characters having more distinctive lines — and the
probe cannot separate them. Cue detectors are regexes over 200-char windows,
hand-checked on six rows only; PDNC only, since the Japanese gold has no
context fields.

**The test that separates the readings, run the same day: the model
defaults to the usual suspects.** `two_stage_attribution.py
--drop-top-speakers 2` asked the same 1,213 minor-speaker rows twice —
full cast, then with the book's two most frequent speakers removed from
the shown cast (Qwen3-14B Q4, reasoning off, local llama.cpp):

| book | full cast | usual suspects removed |
|---|---:|---:|
| Pride and Prejudice (725) | 62.8% | 68.1% |
| The Sign of the Four (255) | 43.1% | 52.2% |
| The Awakening (233) | 55.4% | 62.7% |
| **pooled, paired** | **57.2%** | **63.7%** (+105/−26, p=2e-12) |

In the control arm **52.4% of wrong answers named a usual suspect**; of
the 105 rows the removal fixed, 81 had. So roughly half the selection
errors on minor speakers are a prior toward the leads, and removing the
prior recovers a fifth of those rows. It does not reach the leads' 74.5%,
so line distinctiveness carries the rest. The prior cannot be removed in
production (the leads may be speaking), which makes the lever a prompt
or training signal that gives the model a reason to prefer a minor name
when one fits — the author-balanced and play-script sets are already
shaped that way. A K=5 arm is queued to see whether the effect grows
with the number of suspects removed.

**Evidence** — `two_stage_attribution__usual_suspects_control_20260913.json`,
`two_stage_attribution__usual_suspects_dropped_20260913.json`.

**Three ways to give the model that reason, measured on the same 1,213
rows (2026-09-14).** A one-sentence prompt hint ("do not default to the
main characters…"), reasoning turned on (`reasoning_effort=medium`, budget
1024, same model), and the removal ceiling from above:

| book | full cast | + hint | + reasoning | leads removed (ceiling) |
|---|---:|---:|---:|---:|
| Pride and Prejudice (725) | 62.8% | 66.2% | 65.9% | 68.1% |
| The Sign of the Four (255) | 43.1% | 43.1% | **53.9%** | 52.2% |
| The Awakening (233) | 55.4% | 54.5% | **64.5%** | 62.7% |
| **pooled** | **57.2%** | 59.1% (+66/−43, p=0.035) | **62.9%** (+173/−104, p=4e-5) | 63.7% |

The hint helps one book and is inert on two; reasoning reaches the
removal ceiling on all three — on two books it beats actually removing
the leads. It is the first lever that moves every book, and it costs
thinking tokens on every window (the run took about three times as long
as the control on the same card). Two checks on the hint that matter for
shipping it anyway: on ALL rows (leads included) it never hurt — P&P 68.2
→ 67.9, Sign of the Four 56.1 → 57.3, Awakening 70.5 → 71.2 — and at the
product window on the four light-novel books (base Qwen3-14B, tnr-1, the
chapter-cut "fixed" run as the paired control) it is 477 → 488 of 768
(+45/−34, p=0.26), blank windows 13 → 3. Cheap, never negative, not a
fix on its own.

**Evidence** — `two_stage_attribution__usual_suspects_hint_20260914.json`,
`two_stage_attribution__all_rows_hint_20260914.json`,
`two_stage_attribution__usual_suspects_reasoning_20260914.json`,
`lora_serving_eval__qwen3-14b-base-tnr1-cleangold-minorhint-20260914.json`.
#### Registered before the run: play-script adapters, English vs. mixed (2026-09-13)

A play carries the speaker of every line as part of the text
(`<sp who="#id">` in TEI), so the label needs no annotator, and the sources
are out of copyright. `app/experiments/dracor_trainset.py` builds two
adapter training sets of the same size from DraCor, rows shaped exactly like
the PDNC author-balanced set so `distill_train.py` consumes them unchanged
(`ab_test_runtime/corpora/PROVENANCE.md` has the licences; every TEI file
used carries a CC0 statement and any NC layer refuses the play — `ibs` turned
out to be CC BY-NC 4.0 per file despite the registry's CC0 and was dropped;
plays with more than 120 named characters are skipped, PDNC's largest being 113):

| arm | corpora | rows | plays | Qwen3 tokens |
|---|---|---|---|---|
| English | `lacy`, `am` | 4,000 | 144 | 320,056 |
| mixed | the same + `ger`, `rus`, `dutch`, `pol`, `ar`, equal rows per language (en/de/ru/nl/pl/es ≈ 667 each) | 4,000 | 1,071 | 463,469 |

Rows are matched; tokens are not (Dutch rows run ~190 tokens against
English's ~80), which is recorded here so it is not discovered later.

**What plays teach and do not teach.** The neighbouring lines a row sees
carry no speaker label, so the only route from text to name is the content
of the line — address forms, register, what the character knows. There is
no narrative frame, so nothing here trains the `said X` parsing that the
novel sets supply. The prediction, written before either adapter exists:

- Both arms should move this goal's metric — the pick among roster names
  already present — before they move recall, because content-selection is
  what the training signal is. A lift confined to frame-heavy rows would
  contradict the mechanism and should be treated as noise.
- Mixed vs. English is a diversity question. If the English arm wins, the
  extra languages diluted the signal at a fixed row budget; if mixed wins
  or ties, character voice transfers across languages and the cheaper,
  larger pool is the one to grow.
- A null on both is not a null on plays: it would say the 4k-row budget or
  the Qwen3-14B "mixed" recipe (`RECIPES.md`) is the limit, and the next
  step is a larger set, not a different corpus.

Model and recipe are the one *works* row in `RECIPES.md` for attribution:
Qwen3-14B, `distill_train.py --epochs 2 --max_len 2048`, one seed each,
scored by the product harness (batch 25, four clean-gold books, paired
base/LoRA) against that row's +7.8. Results go in `RECIPES.md` as rows only
once the paired artifact exists.

**Result (2026-09-14, tnr-2 A6000, one seed each, same base rows):**

| arm | base | LoRA | paired | local_series_0103 | local_tag_04 | local_series_0016 | local_series_053 |
|---|---:|---:|---|---:|---:|---:|---:|
| English | 61.7 | 57.8 | **−3.9** (+79/−109, p=0.034) | 285→265 | 58→50 | 72→79 | 59→50 |
| mixed | 61.7 | 62.2 | +0.5 (+91/−87, p=0.82) | 285→287 | 58→51 | 72→84 | 59→56 |

Neither arm reaches the novel "mixed" set's +7.8; the English arm hurts,
the mixed arm is a null. Read against the registered prediction: the
mixed-vs-English half came out the way the "diversity helps or ties" branch
said (mixed ≥ English, by 4.4 points on the same rows), but the first half
did not — no lift on the pick-among-roster metric at all, so the
"content-selection transfers from plays" mechanism is not supported at this
budget. The one consistent gain is local_series_0016 (+7 and +12 of 133), the book
with the most bare, frame-less dialogue; both arms lose on local_series_0103,
local_tag_04 and local_series_053. The third bullet applies: this is a 4k-row,
one-seed null on plays, not a verdict on the corpus — but the next step is
not a bigger DraCor set on its own; it is DraCor rows mixed into the novel
set, since plays cannot teach the frame parsing the losing books need.
Evidence — `lora_serving_eval__qwen3-14b-dracor-{en,mixed}-a6000-product-batch25-20260913.json`.

**Follow-ups, same harness and rows (2026-09-14).** Prose-play frames
(the same English plays rendered as `X said` prose, PR #558) turn the −3.9
into +2.9 — the frame was the missing piece, as the paragraph above
predicted. RiQuA (Papay & Padó 2020: 2,180 quotes on public-domain novels
whose annotated speaker is a named span in the text; the authors publish it
for "use, modification, and experimentation"): 61.7 → 67.7, **+6.0**
(+110/−64, p=0.0006), up on all four books (local_series_01 +5.0, local_tag_04 +8.0,
local_series_0016 +4.5, owari +8.6). That is the best per-row source found: a tenth
of the mixed set's rows for three quarters of its lift. Two things were
tried to get more of it and closed the same day: RiQuA has no coreference
layer, so its 1,857 pronoun-speaker quotes can only be recovered by a rule;
the obvious dialogue-turn rule (previous quote's named addressee, else the
speaker two turns back) resolves 726 of them and was hand-checked on 30 —
**10 correct**. A 33%-correct label set would poison the adapter, so the
rejected half stays rejected (`scratchpad riqua/pronoun_probe.py`). The
rights-clean stack (20 PDNC train books + RiQuA + prose plays, 10,154 rows),
RiQuA at 3 epochs, and the stack with RiQuA counted twice are queued on
tnr-2 to see whether a publishable-source adapter reaches the mixed set's
+7.8/+8.5. Evidence —
`lora_serving_eval__qwen3-14b-dracor-en-prose-a6000-product-batch25-20260914.json`,
`lora_serving_eval__qwen3-14b-riqua-a6000-product-batch25-20260914.json`.

**A different base model moves this goal more than any adapter has
(2026-09-14).** Muse-Glimmer-30B (UD-Q3_K_XL) with reasoning on at the
"low" strength, the request-level JSON schema and the shipped minor-speaker
rule, **no adapter**, on the four clean-gold books at the product window:
**81.5%** (626/768), zero blank rows — local_series_0103 86.0, local_tag_04 73.9,
local_series_0016 82.0, local_series_053 74.7. Qwen3-14B base on the same rows with
the same prompt: 71.9 / 67.0 / 56.4 / 45.1 (63.0 pooled); its best adapter
is 68.8. The base arm alone clears the 75% line on the pooled number and on
two books; local_series_053, which no Qwen adapter has moved past 59, goes to
74.7. What the number does not say: it is one seed at temperature 0 (which
is deterministic here), on the same four light novels every attribution
number in this file rests on, and it costs reasoning tokens on every window
(~44 s per 25-line window on an A6000). The Muse adapters cannot yet be
measured with reasoning on — their trainer never supervised the first answer
token, so they emit a malformed header the parser rejects (RECIPES, "trainer
loss window") — and the retrains are queued. Evidence —
`lora_serving_eval__muse-glimmer-30b-task4k-multin-tplfix-seed2-tnr0-product-batch25-q3-jsonschema-reasoninglow-baseonly-hint-20260914.json`
(the tag names the adapter file the server was started for; `--base-only`
scored the base arm alone), the Qwen row from
`lora_serving_eval__qwen3-14b-base-tnr4-cleangold-prompt-current-20260914.json`.

**Prompt wording, measured rather than argued (2026-09-14).** A rewrite of
the attribution prompt as a seven-step decision order (`probe/attribute-prompt-v2`)
against the shipped prompt, Qwen3-14B base, same rows: 63.3 vs 63.0
(+51/−49, p=0.92). Null; nothing to promote. Four further arms that change
how the question is asked (alias-grouped roster, passage form, incremental
memory, Michel et al.'s prompt shape) all came back at ~25% — an instrument
fault, not a result: the harness sends the model only the SPOKEN lines and
carries the narration in each entry's neighbour context, and the variant
provider rebuilt the request without it (1,305 characters against 11,541).
Fixed on the probe branch with a test and requeued; until those land, no
claim about the variants stands. Evidence —
`lora_serving_eval__qwen3-14b-base-tnr4-cleangold-prompt-{current,v2}-20260914.json`.

**The variants, fixed and measured (2026-09-17/18).** With the neighbour
context restored the variants stop reading at 25%, and one of them is the
largest single change to selection this goal has recorded. Qwen3-14B base,
reasoning low, same 768 rows: shipped prompt 65.9 / 66.1 → Michel et al.'s
passage shape (`michel`) **78.0** → the rewrite with a minor-speaker rule
and the previous window's speakers (`michel2`) 77.5 → the same plus 2,000
characters of surrounding narration (`michel2_full`) **82.0** (630/768,
3 blank; 87.3 / 81.8 / 85.7 / 66.7). With reasoning off the order is the
same at a lower level (69.3 / 74.5). The +16 is the prompt alone — no adapter
— and exceeds the best adapter measured on this base under the shipped prompt
(rights-clean, +11.9 on the product's own card). The ordering
default < michel < michel2 < michel2_full replicates on DeepSeek v4-pro
(91.1 → 91.8 → 93.2 → 94.9) and Qwen3.6-35B-A3B (michel 86.6 → michel2 87.5
→ michel2_full 89.6); Qwen3.8-27B puts michel2 (90.9) above michel2_full
(89.8), and Muse-Glimmer-30B loses 3 under `michel` (81.5 → 78.6) with its
michel2 cells still queued. The worked example (`michel2_shot`) adds nothing
over michel2_full on DeepSeek (93.8). One caution stands: an adapter trained
under the shipped prompt loses under `michel` (rights-clean −2.9), so a
prompt change and an adapter are not additive until the adapter is retrained
on the new shape (RECIPES, "Attribution adapters"). Evidence —
`lora_serving_eval__qwen3-14b-{michel,michel2,michel2full}-{low,none}-tnr1-cleangold-replication-20260917.json`,
`lora_serving_eval__deepseek-v4-pro-api-cleangold-batch25-thinking-off-{michel,michel2,michel2_full,michel2_shot}-20260917.json`,
`lora_serving_eval__qwen36-35b-a3b-thinking-{michel,michel2,michel2_full}-tnr0-*-20260917.json`,
`lora_serving_eval__qwen38-27b-q4km-{michel,michel2,michel2_full}-tnr0-*-20260917.json`,
`lora_serving_eval__muse-michel-{low,none}-tnr1-cleangold-replication-20260917.json`.

**The family wins on the shipped base too (2026-09-18).** Muse-Glimmer-30B,
reasoning low, `michel2`: **665/768 = 86.6%**, 0 blank (local_series_0103 90.4,
local_tag_04 81.8, local_series_0016 84.2, local_series_053 82.1) - paired on the same
rows +68/−29 against the shipped prompt's 81.5 and +76/−15 against
`michel`'s 78.6. The worked example never helps: `michel2_shot` reads 75.7
on Qwen3-14B (27 blank), 86.6 on A3B, 90.1 on Qwen3.8 against fulls of
82.0 / 89.6 / 89.8. Evidence -
`lora_serving_eval__muse-michel2-low-tnr1-cleangold-replication-20260917.json`,
`lora_serving_eval__qwen3-14b-michel2shot-low-tnr1-cleangold-replication-20260917.json`,
`lora_serving_eval__{qwen38-27b-q4km,qwen36-35b-a3b-thinking}-michel2_shot-tnr0-*-20260917.json`.

---

**The arm is written "open-roster" rather than by its bare code name.**
`test_goals_navigation` decides which half a goal belongs in by reading its
status words, and treats a goal claiming both statuses as unfinished - which is
right, and is why 2.6 stays where it is. This section used to name that arm by
its code name, which is one of those two status words, so the check read the
whole goal as unfinished. Its placement in Part I passed for two weeks while
its own target line said MET. Do not restore the code name here.

**Promoted to Part II on 2026-08-20**, after checking the claim rather than
taking the wording: pooled selection 62.9% at 91.6% recall clears the target,
every individual book clears 50% selection, and the result survives dropping
`local_tag_04` - whose source file was later found corrupt (6,662 replacement
characters, no quote marks) - at 61.5% selection and 91.8% recall over the
remaining 694 rows. `local_series_0016`'s own recall is 84.6%, just under the 85%
figure, which the target states pooled rather than per book.

## 7. The finished audiobook

### 7.2 The text we extract is the text in the book

> **What this is.** Checking that what we pull out of an EPUB is complete,
> correctly ordered, and free of things the book does not contain.
>
> **Why it matters.** This is the first stage of the pipeline, and everything
> downstream inherits its mistakes. A dropped chapter heading is a missing
> signpost; a duplicated one is a sentence the narrator reads twice.

**Metric** — TOC entries resolved; headings neither lost nor duplicated,
measured on real books rather than fixtures.
**Probe** — `app/experiments/epub_extraction_fidelity.py`, which instruments
the shipped extractor rather than reimplementing its judgement, and exits
non-zero when anything is duplicated or dropped so a chain can gate on it.
**Current** — across the six shipped local_title_001 EPUBs, 2026-08-16:

| | |
|---|---|
| TOC anchors resolved | **89 / 89** |
| unresolved | 0 |
| titles inserted | 0 |
| **duplicated** | **0** |

**MET.**

**Why this goal exists is the measurement that opened it.** The same six books
on the morning of 2026-08-16, before the duplicate check was fixed: 89 of 89
anchors resolved, and all four titles the extractor judged missing were
**already in the text**, differing only by curly quotes, dash variants, or a
`Volume 40` / `Light Novel` prefix. Zero titles recovered, four headings
duplicated — each read aloud twice by the narrator.

**Every unit test passed throughout.** Synthetic fixtures match themselves
exactly, so none could express the defect. Extraction was the one stage
measured only against material we wrote ourselves, and that is precisely how
a feature ran over the whole library degrading every book in it while the
suite stayed green.

**Target — 0 duplicated and 0 dropped headings across the shipped library.**
Met, and now re-runnable rather than remembered.

---

## 2. Voice — does it sound like the target speaker


### 2.2 Repair the Chinese anchor

> **What this is.** Making sure the measuring instrument works before trusting
> what it measures.
>
> **Why it matters.** In Chinese, the narrator scored **worse against herself**
> than the synthetic voices scored against her. Read that again: the real person
> was judged less like herself than a machine imitation was. That is impossible
> as a fact about voices, so it is a fact about the ruler. Any Chinese voice
> conclusion drawn from this data is unreliable — including the flattering ones.
>
> **Why this is reachable.** There is an obvious suspect. The Chinese clips are
> much shorter — about 3 seconds, against 7 for English — and this kind of
> voice-fingerprinting is known to get shaky on short audio. Testing it is
> cheap: chop the English clips down to 3 seconds and see whether its ceiling
> collapses too. If it does, we have the answer in an afternoon.

**Metric** — `human_vs_human` must exceed every arm it bounds.
**Probe** — `find_invalid_anchors` in `ljspeech_score.py`, tested in
`app/tests/test_score_anchor.py`. Anchor construction: `build_anchor_side`.
**Current** — **CAUSE FOUND AND FIXED 2026-08-06.**

**Clip length was the whole cause**, established in both directions:

| direction | result |
|---|---|
| truncate ENGLISH clips to the Chinese median (3.17 s) | anchor **0.783 → 0.632**, below its own clone arm |
| join same-speaker CHINESE clips to 6.9 s | anchor **0.670 → 0.837**, clears both arms |
| join to 10.2 s / 13.6 s | 0.867 / 0.901 |

Shorten a good anchor and it breaks; lengthen a broken one and it repairs. Not
the corpus, not the narrator, not the language, and not ECAPA being unsuited to
Chinese — the clips were too short for a speaker embedding to be stable.

**The fix needed no new data.** All 150 Chinese clips are one speaker, and a
speaker embedding does not care about sentence continuity, only about quantity
of voiced material. `build_anchor_side` now joins consecutive same-speaker
clips until each side of the anchor carries `ANCHOR_MIN_SECONDS = 7.0`, chosen
from the knee of that curve.

**Target — every eval set's anchor above all of its arms. MET, confirmed in
evidence 2026-08-07.** All three sets re-scored, `anchor_invalid` empty in
each:

| set | anchor | clone | LoRA |
|---|---|---|---|
| English | 0.8328 | 0.7567 | 0.6899 |
| Japanese | 0.8355 | 0.7789 | 0.7551 |
| Chinese | 0.7655 | 0.7651 | 0.7197 |

Chinese clears its clone arm by **0.0004**. That satisfies the target and is
not a margin to lean on: a Chinese result that depends on the anchor sitting
above the clone should be treated as unresolved rather than passing.

**What this retroactively rescues.** The Chinese ARM numbers were always fine —
clone 0.765, LoRA 0.720. Only the yardstick was broken, so those measurements
become readable rather than being discarded.

**A note for other eval sets.** Any future set whose clips are short inherits
this. The guard is `find_invalid_anchors`, which now has a known cause to point
at rather than only a symptom.

---

### 2.3 Adapters that stop talking

> **What this is.** Making sure a trained voice knows when the sentence is
> over.
>
> **Why it matters.** This one already bit us, expensively. Two trained voices
> produced **163.8 seconds of audio for a 7-second line** — every single time.
> They never learned to stop, so they babbled until the system cut them off. The
> cruel part: the training reports looked completely normal. Nothing was wrong
> until you actually listened.
>
> **Why this is already met, and how it stays met.** The cause turned out to be
> one setting — the training speed dial — set five times too high. Turned down,
> three voices in three languages all came out correct. It is now checked
> automatically two ways: a short listening test before any voice is used, and a
> test that stops the wrong setting from creeping back in.

**Metric** — median generated duration ÷ human duration, per adapter.
**Probe** — `app/experiments/verify_adapter_stops.py`, gate at 3.0x.
**Current** — 1.01x / 0.87x / 0.94x across the three languages. **MET.**

**Target — hold median within 0.8–1.25x, and never ship an adapter above
3.0x.**

Training loss looked ordinary (2.9 and 3.4), so only generated output reveals
this. Protected by the gate plus `app/tests/test_training_defaults.py`.

**THIS GOAL IS ONE-SIDED, measured 2026-09-04.** It was written for runaway
generation — the adapter that emitted 163.8 seconds for every held-out line —
and gates only the UPPER tail. Two failures found by looking at clips fall
outside what it can detect, and neither is a threshold that could be tightened:

**Stopping early is ungated and invisible to a median.** Four clips of 1,417
stopped mid-sentence. Removing all four moves the median heard/asked ratio by
**0.0000** — not a threshold problem, but what a median IS. There is no lower
bound in the target.

**Repetition produces a NORMAL duration.** The worst clip asked 21 words and
produced 23 — ratio **1.10**, inside this goal's 0.8–1.25x band — by saying
"tanji tanji tanji tanji". A duration metric cannot see a loop by
construction, because filling the right amount of time is what a loop does.

Recorded here rather than reopening the goal: 2.3 does what it claims and does
it correctly. It claims less than its title suggests. See 3.2.

---

### 2.4 Duration fidelity in normal use

> **What this is.** Whether a spoken line lasts about as long as a human would
> take to say it.
>
> **Why it matters.** A line delivered in three-quarters of the natural time
> sounds rushed and clipped. It is the same *kind* of fault as the babbling
> voices above — wrong length, no error message, nobody told — but in the
> opposite direction and much subtler, which is exactly what makes it easy to
> ship by accident.
>
> **Why this is reachable.** Five of the six measured cases are already inside
> the target. Only Japanese zero-shot cloning sits outside it, so this is one
> specific case to investigate, not a broad weakness.

**Paired-reference follow-up completed 2026-09-30.** On the same 150 held-out
Chinese lines, the long reference fails the existing three-times-human
maximum-duration gate on 49/150 clips; the original short reference fails
on 0/150. This is a runaway gate, not the goal's narrow fidelity band, and
neither count substitutes for that band. All failures remain recorded.
Japanese grouping produced 180/180 duration-valid clips over two seeds,
closer to human duration than separate clips in 21/30 and 24/30 pairs.
This confirms these frozen comparisons, not a general pacing or listening
pass. The existing median status is retained and per-line spread remains
open. Evidence: [completed follow-ups](docs/results/thunder-completed-followups-2026-09-30.md)
and [Japanese controls](docs/results/thunder-japanese-development-2026-09-30.md).

**Metric** — mean `dur_ratio` across held-out lines (1.00 = matches the human).
**Current** — 100 clips per language, both arms, 2026-08-08, plus the
narrator-controlled Japanese clone replication below (`duration_probe.py`).
**MET at the median; per-line spread remains a quality opportunity.**

Reproduced unchanged on 2026-08-12 in
`duration_probe_20260811_overnight.json`: Japanese clone median **0.7584**
with **94.0%** of clips outside the band. This confirms the baseline; it is
not an intervention or an improvement.

**CONFIRMED AT LIBRARY SCALE WITH A NULL — 2026-09-04.** The evidence above
is 100 clips per language. The fidelity control arm scores **1,417 clips across
74 adapters**, and adds the comparison this goal never had: the same clips
rendered by the engine's stock voice, which is asked to match nobody.

| | mean `dur_ratio` |
|---|---|
| LoRA voices | **0.9990** |
| stock voice | 1.2974 |

A voice imitating nobody runs **30% long**; the adapters land within 0.1% of
the human. Duration fidelity is not merely met, it is the thing the adapters do
best, and the size of the effect was invisible while there was nothing to
compare against. This does not touch the per-line spread, which remains the
open half.

Evidence: `ab_test_runtime/experiments/library_fidelity_control_ryan_seed20260925.json`
paired with `ab_test_runtime/experiments/library_fidelity_seed_20260925_n20_full75.json`.

**Diagnosed 2026-08-15: the comparison does not isolate a duration defect.**
The Japanese clone's generated pace matches the pace implied by its reference
clip: generated duration / reference-rate-predicted duration has median
**1.023** across the same 100 lines. The reference reads 38 non-space
characters in 5.166 s (7.36 chars/s), while the held-out book's human is about
26% slower. Slowing production output to match that different reading would
erase the cloned speaker's pace.

The valid same-speaker measurement was completed 2026-08-15. Thirty held-out
clips and the excluded reference all come from the same *Kokoro* LibriVox
recording, whose 103 chapters are read by ekzemplaro. Japanese clone median is
**0.9269**, inside the 0.90–1.10 target (p10–p90 **0.78–1.05**, 43.3% outside).
The old 0.758 result was therefore dominated by reader/session pace mismatch,
not evidence for language-specific time stretching. Evidence:
`kokoro_same_speaker_generate.json` and
`duration_probe_same_speaker_20260815.json`.

**Outlier analysis, 2026-08-15.** Reading the 30 generated WAVs directly found
that ratio variation tracks text length more than source duration: Spearman
correlation is +0.486 with non-space character count, +0.407 with the human's
characters/second, +0.226 with punctuation, and only +0.184 with human clip
duration. The shortest-text tertile has median ratio **0.845**, versus **0.962**
for the longest. This is a targeting clue, not a causal result at n=30; a
length-controlled intervention is the next duration experiment. Evidence:
`duration_outlier_analysis.json`.

| arm | median ratio | p10–p90 | clips outside band |
|---|---|---|---|
| English LoRA | 0.959 | 0.83–1.09 | 35% |
| English clone | 1.018 | 0.85–1.17 | 35% |
| Japanese LoRA | 0.929 | 0.78–1.15 | 57% |
| Japanese clone | **0.758** | 0.65–0.86 | **94%** |
| Japanese clone, same narrator/book | **0.927** | 0.78–1.05 | 43% |
| Chinese LoRA | 0.935 | 0.83–1.10 | 45% |
| Chinese clone | **0.896** | 0.78–1.03 | 57% |

**This is the twelve-clip finding that survived.** The Japanese clone arm was
0.76 at n=12 and is 0.7584 at n=100 — the same number to three decimals. Three
other twelve-clip findings dissolved under proper sampling on the same day
(2.5's two cells, 2.6's jitter), so the lesson is that sample size has to be
checked, not that small samples are always wrong.

The per-clip column is new and was hidden by the medians. Every arm, including
the four whose medians pass, puts a third to a half of its individual clips
outside 0.90–1.10. A median near 1.0 built from clips scattered on both sides
is a different defect from a uniformly rushed arm, and only the Japanese clone
is uniform: at 94% outside with a p90 of 0.86, nearly every clip is short, not
merely the average.

**Target — every arm within 0.90–1.10.**

The existing safety check catches runaway voices at 3.0x. It cannot see 0.76.

---

### 2.8 A voice stays the same voice across a whole book

> **What this is.** Whether a voice slowly wanders into someone else over the
> course of a book, rather than staying recognisably one person.
>
> **Why it matters.** The product is ten hours of one consistent voice. Every
> other voice measurement here is a SINGLE LINE, and a slow drift is invisible
> to them: each line is scored against its own reference, so a voice that
> wandered steadily would score the same at the start and the end while
> sounding obviously wrong to someone who sat through it.
>
> **The answer is that it does not drift.** Measured at book length, a voice is
> as much itself on line 2000 as on line 1.

**Metric** — speaker similarity to an anchor built from the opening lines, as a
function of position through the run.
**Probe** — `app/experiments/voice_drift.py`.
**Current** — 2026-08-08, three adapters, **2000 consecutive lines each**, zero
failures. **MET.**

| adapter | first third | last third | fitted change |
|---|---|---|---|
| husky_tenor_30s_m_literary | 0.776 | 0.771 | −0.005 |
| warm_mezzo_30s_f_fantasy_2 | 0.739 | 0.738 | +0.009 |
| warm_baritone_40s_m_2 | 0.728 | 0.728 | +0.004 |

**Target — |drift| ≤ 0.03 across a book-length run.** All three clear it with
an order of magnitude to spare.

#### The 400-line result was noise, and this supersedes it

An earlier run over 400 lines reported drift of −0.018, −0.050 and −0.017 and
was written up here as a real defect, with pitch rising +1.9% to +6.6% offered
as its mechanism. At five times the length **every part of that reverses**:

| | 400 lines | 2000 lines |
|---|---|---|
| husky_tenor_30s_m_literary | −0.018 | −0.005 |
| warm_mezzo_30s_f_fantasy_2 | **−0.050** | **+0.009** |
| f0 across the run | **rises** 1.9–6.6% | **falls** 1.2–4.3% |

A trend that shrinks toward zero as the sample grows, and whose direction
flips, is line-to-line variation being fitted as a slope. Four hundred lines
was simply too short: normal variation over a few hundred lines looks like a
trend, and `polyfit` will always return one.

**What did not change:** vocal tract length is stable to within 1% over 2000
lines on all three adapters, and HNR within 1%. The speaker's physical voice
properties hold. Those were flat at 400 lines too, and they are the numbers
that were right both times.

**The lesson, since this is the second time it has bitten.** The original entry
carried the caveat — *"a 400-line drift of −0.05 does not license a claim about
5,000 lines; whether it is linear, plateaus, or accelerates is unmeasured"* —
and the goal was still written as though the drift were real. Stating a caveat
is not the same as heeding it. A measurement that cannot distinguish trend from
noise should be reported as **NO BASELINE**, not as a defect with a target
attached.

---

## 3. Reliability — does a run finish and produce the right thing

#### What "the same voice" does not yet include

The criterion above is drift in a speaker measure across a long run, and it is
met. It is narrower than the goal's title. Natural long-form read speech has
properties nobody has checked in our output — ParaTTS (TASLP 2022) names three
from the phonetics literature: **pitch reset** at the start of a paragraph,
**declination** across it, and **lengthening** at initial and final positions.
It also describes our exact architecture as its baseline: "synthesize each
sentence in a paragraph and then combine them… the prosody in the combined
paragraph speech may become inconsistent."

Attempted on 2026-08-21 and **not decidable**: across the 14 narration runs in
the one rendered chapter, the aggregate looked like declination (−7.8 Hz from
first third to last) but the paired test says otherwise — 8 runs down, 6 up,
sign test p = 0.79. Fourteen runs cannot answer it; more rendered audio can.

Recorded because the aggregate is tempting and wrong, not because the question
is settled.

### 3.1 Chunk completion on script generation

> **What this is.** A novel is too long to process at once, so it is cut into
> chunks. This tracks how many chunks get through without the app giving up on
> them.
>
> **Why it matters.** A failed chunk is a hole in the audiobook. Runs take
> hours, so failures discovered at the end are expensive in wall-clock time and
> in patience.
>
> **Why 99% is reachable.** The failures have been studied and sort into two
> named groups: one is a near-miss against a threshold and is fixable by
> adjusting that threshold; the other is the model occasionally losing the plot
> for no reason connected to the text. Neither is mysterious. One book in the
> most recent run completed 9 chunks out of 9 cleanly, so clean runs plainly
> happen.

**Metric** — chunks completing without exhausting retries.
**Probe** — `logs/review_responses.log`, per-run logs.
**Current** — every saved book carries a `<name>.json.generation_quality.json`
recording `total_chunks`, `accepted_chunk_count` and, on newer runs,
`model_name`. Read across all 34 of them 2026-08-08
(`chunk_completion.py`), no inference required:

| model | books | chunks | completion | worst book |
|---|---|---|---|---|
| gemma-4-e4b-uncensored | 19 | 1313 | **100.00%** | 100% |
| *unrecorded* | 15 | 1586 | 25.28% | 1.0% |

**MET on the only model that can be attributed** — gemma-4-e4b completes every
chunk of every book, 1313 for 1313, against a 99% target.

**The development set was MET before broader shipped-model reliability was.**
All four development books completed every chunk on qwen3-14b on 2026-08-10:

| book | chunks | completion |
|---|---|---|
| local_series_0103 (run A) | 49/49 | 100% |
| local_series_0103 (run B) | 49/49 | 100% |
| local_tag_04 | 81/81 | 100% |
| local_series_0016 | 45/45 | 100% |
| local_series_053 | 110/110 | 100% |

Two of these were ungeneratable 24 hours earlier. local_series_0103 failed at chunk 1
of 49 because the repair logic refused a book for faithfully reproducing its
own repeated title; local_tag_04 was refused at the source gate over 6,662
replacement characters. Both are fixed, and local_series_0103 was run twice because one
success does not distinguish a reliable book from a lucky one.

The unseen-book run on 2026-08-12 then found two new deterministic blockers:

| book | accepted chunks | result |
|---|---:|---|
| local_series_0018 | 58/58 | written |
| local_series_0023 | 120/120 | written, 11,387 entries |
| collect_7 | 132/154 | failed at chunk 133 |
| local_series_0106 | 24/70 | failed at chunk 25 |

That is **334/402 = 83.1%** completion across the four unseen books, below the
99% target. Both failures exhausted the fixed retry policy and preserve valid
checkpoints. `local_series_07` repeatedly expanded a short repetitive passage until the
16,384-token ceiling; `local_series_0106` repeatedly omitted parts of one passage even
after adaptive splitting. Retrying either unchanged is not a new measurement.
At that point the overall status was therefore **open**: the development books
were 100%, but the shipped model had not generalised that reliability to these
unseen formats.

**Both blockers are now diagnosed without retrying them unchanged.** local_series_07's
source contained extreme repeated phrases (up to 41 repeats) and confusable
Cyrillic characters. Source normalization collapsed the pathological repeats;
the completed artifact now records **154/154**, with chunk 133 accepted on its
first attempt at 99.1% source-token recall. local_series_01's single-pass outputs ended
normally but repeatedly omitted the same prose: full-chunk recall stayed
82.7–85.8%, and recursive halves/quarters were no more reliable, ruling out a
context ceiling. The production three-pass path deterministically presegments
quotes and completed the entire **71,602-word, 3,305-entry** book across 142
chunks.

**MET on an unseen four-book current-path rerun, 2026-08-16.** The clean
qwen3-14b campaign in `unseen_three_pass_20260815` completed **807/807 chunks
(100%)**, 411,746 words and 15,728 entries with no failure codes: local_series_0018
110/110, local_series_0106 142/142, local_series_0023 241/241, and collect_7 314/314.
This clears the 99% target on every book and confirms that the three-pass escape
path generalises across the four previously unseen formats.

**The qwen2.5-14b figures this goal used to quote are still not in the evidence
tree**, and the 15 historical failures remain unattributable - their manifests
record no model. That is now impossible for new runs, since both failure call
sites record `model_name`.

**The 15 failures cannot be attributed to any model, and that is the finding.**
All 15 have `status: failed` with `failure: chunk_failed_after_retries` after 8
to 33 attempts — genuine exhaustion, not interrupted runs. None records
`model_name`. All 15 response logs survive in `logs/responses/`, and none of
them names a model either: they record chunk, attempt, finish_reason and token
counts only. So the worst generation failures this app has ever produced are
permanently unattributable.

---

### 3.2 Every generated file is real audio

> **What this is.** Confirming that every audio file the app claims to have
> made actually exists and actually contains sound.
>
> **Why it matters.** The worst failures are the quiet ones. A missing or empty
> file that nothing complains about becomes a silent gap in the finished
> audiobook, discovered by a listener rather than by us.
>
> **Why this stays at zero.** All seven ways the app can produce audio were
> routed through a single checkpoint, so there is one place to verify rather
> than seven places to remember. A new generation path cannot bypass it without
> deliberately going around.

**Metric** — files that are absent, empty, or unreadable after generation.
**Probe** — `validate_generated_audio` in `app/audio_validation.py`, funnelled
through `_save_wav`.
**Current** — 0 known escapes since the funnel was added. **MET.**

**AND THE AUDIO SAYS THE WORDS.** This goal checks that a file exists and can
be opened; what is IN it is checked at run time by nothing — `tts.py` and
`project.py` have no transcribe-back, no word-error check and no truncation
detection, so every shipping gate sits upstream on text.

It had been measured once, on the shipped chapter audio: `chapter_validation.json`,
150 contiguous clips, **0.59% WER**, 2 failed, 0 truncated.

**2026-09-04 adds scale and a NULL**, which that run had neither of. 2,834
clips — the same 1,417 validation lines through both arms of the fidelity
control, whisper.cpp `small.en`:

| | LoRA voices | stock voice |
|---|---|---|
| word error rate | **2.51%** | 4.29% |
| clips failed | 42 (3.0%) | 105 (7.4%) |
| truncated | **4** | 0 |
| non-speech / generation failures | 0 / 0 | 0 / 0 |

**The adapters say the words better** — half the error rate on identical text.

**ON SHIPPED BOOK TEXT the damage is all in non-prose.** 76 segments per arm,
half prose and half non-prose, same segments both arms:

| | LoRA | stock |
|---|---|---|
| pooled WER | 20.16% | 25.47% |
| **prose** | **1.65%** | 2.01% |
| **non-prose** | **32.08%** | 40.57% |

Prose is near-perfect and non-prose is twenty times worse **in both arms**, so
this is the ENGINE meeting non-prose, not an adapter defect — the same shape as
the pitch-spread null at 2.5. **Do not compare 20.16% with 2.51%**: different
material, the pooled figure moves with the prose/non-prose mix, and the class
split is the number to quote.

**THE 200-CHARACTER CAP CARRIES NO QUALITY CLAIM.** WER is LOWER on longer
text in both arms (2.57 → 1.68 LoRA, 4.34 → 3.58 stock). It is a request-size
convention.

**A SECOND FAILURE MODE, OBSERVED ONCE AND NOT SIZED.** Rendering the worst
clips (6.5) showed the top failure is not mis-transcription but the model
LOOPING: asked "you think people would stay in iro...", it produced "tanji
tanji tanji tanji tanji" — 81% word error from a stuck syllable. No metric here
would separate that from ordinary inaccuracy: not 2.3, since that clip asked 21
words and produced 23 (ratio 1.10, inside its band, because a loop fills the
right amount of time); not this goal's file check, since the audio is real and
decodable; not 2.1 or 2.5, since timbre and pitch may be fine while the words
are one syllable repeated. **NOW SIZED — 2026-09-04.** `detect_repetition.py` measured the longest
back-to-back repeat of one token across all **2,834** transcribed clips, both
arms:

| | value |
|---|---|
| median longest run | 1 |
| p90 | 1 |
| max | **17** |
| clips repeating a word 3+ times | 5 (0.18%) |
| clips repeating 4+, 5+, 8+ | **1** (0.04%) |

**The failure is real and rare.** The 17-in-a-row clip is the "tanji" one, 78%
of its transcript a single token — and it is the only clip anywhere past a run
of three. At the milder end the five split **2 LoRA / 3 stock**, so nothing
suggests adapters cause it; the one severe case being LoRA is a sample of one.

**Still no threshold is asserted.** A gate invented from 2,834 clips with a
single severe case would be a guess wearing a number. What the scan gives is a
denominator: whatever looping costs, it costs it on roughly 1 clip in 2,800,
and any future arm can be compared against that.

**THE REAL GAP: 4 truncations, all in the LoRA arm, none in the control.** All
four are the model stopping mid-sentence — 14 words asked and 8 heard, 27 and
8, 29 and 17, 21 and 9, whole clauses recorded as deletions. Truncation has no
upstream gate anywhere and appears only on the path the product ships.

**What is NOT claimed.** One seed, one library, English only; rows containing
kana or kanji are excluded by the manifest builder rather than scored badly,
since `small.en` would return a low number meaning "wrong model". Nothing here
says the audio sounds good — it says the right words are in it.

Evidence: `ab_test_runtime/experiments/tts_output_validation_{adapter,control}_seed20260925.json`,
`ab_test_runtime/experiments/wider_tts_NARRATOR.json`,
`ab_test_runtime/experiments/wider_tts__test_voice.json`,
`app/experiments/tts_clip_view.py`.

**Target — 0. Any regression is a release blocker.**

---

### 3.3 One character, one voice

> **What this is.** Making sure two different characters never end up sharing
> the same voice by accident.
>
> **Why it matters.** This was a real bug with a memorable shape. The app
> stripped titles from names to help match them — so "Mr. Bennet" and
> "Mrs. Bennet" both became "Bennet", and a husband and wife were given one
> voice between them. It affected six books out of twenty-eight. Nothing
> errored. The audiobook was simply wrong, and only a listener would ever know.
>
> **Why this stays fixed.** Both directions are now tested, which matters
> because the first attempt at a fix broke the opposite case: "EMILIA" and
> "Emilia" are one character and *must* be merged, while Mr and Mrs Bennet are
> two and must not.

**Metric** — distinct roster entries sharing a voice through a name-matching
bug.
**Probe** — `app/tests/test_generate_personas.py`.
**Current** — fixed. **MET.**

**Target — 0, with the couple case and the case-variant case both tested.**

**Scope — this metric covers only "two different characters wrongly share one
voice."** It does not cover one character holding two voices (below), and it does
not cover the `design` voice type: that type intentionally draws a fresh voice
per line (seed `-1`, see `docs/wiki/Voice-Types.md`), so a character left on Voice
Design does *not* have one voice. The README's "one character has one voice"
claim is qualified to exclude it. `app/tests/test_character_voice_seed.py` pins both
the stable seeds for Custom/Clone/LoRA/built-in voices and the design sentinel,
so the exclusion cannot drift silently.

#### The inverse case is real, and this metric does not cover it

Measuring the rendered chapter on 2026-08-21 (`character_distinctiveness.py`,
150 clips, 5 characters) found **one character rendered as two voices**:
`NATSUKI SUBARU` at **181.4 Hz** and `Subaru` at **264.8 Hz**,
**6.55 semitones apart**, on a listener threshold of about 1.95. The script
split one person across two labels and the pipeline gave each its own voice.

That is not what the metric above counts. This goal asks whether two DIFFERENT
characters wrongly share ONE voice; this is one character wrongly holding TWO.
The mechanism differs too — no name-matching bug is involved, the labels simply
never merged. **Open, and uncounted by the current probe.**

The same run flagged `LITTLE GIRL` and `SATELLA` — genuinely different
characters — at **0.90 semitones**, below the threshold. Whether they are
distinguishable by timbre is not something pitch can answer, and is one of the
questions in the listening package under 6.5.

---

### 3.4 Reproducible output

> **What this is.** Running the same job twice with the same settings should
> produce byte-for-byte identical audio.
>
> **Why it matters.** Without it, no comparison is trustworthy. If two runs
> differ on their own, there is no way to tell whether a change improved
> anything or the dice simply landed differently. Reproducibility is what makes
> every other number on this page mean something.
>
> **Why this is reachable.** It is already done for audio. Voices were being
> generated without a fixed starting seed for 70 of 71 characters; each now
> derives a stable one from its own name. The same discipline needs extending to
> the text side.

**Metric** — identical seed and inputs produce byte-identical audio.
**Probe** — waveform SHA-256 comparison.
**Current** — seeded generation confirmed deterministic; `character_voice_seed`
now derives a stable per-character seed. **MET for TTS.**

**Scope — "identical seed and inputs" requires that a seed is actually supplied.**
The waveform-SHA-256 probe above establishes byte identity for seeded rendering
paths. What #2140 adds on the Designer path is narrower and is all that is
verified there: `POST /api/voice_design/preview` accepts a pinned seed only in the
portable range (`-1`, or `0..2**64-1` — torch and the MLX worker both use unsigned
64-bit seeds), forwards it to the engine, and records that seed with the effective
language in a server-owned receipt bound to the preview's bytes. A save persists
the seed only when it agrees with that receipt; an unverifiable legacy preview
claims none. Two real-synthesis Designer previews with the same seed have NOT
been compared byte-for-byte — the synthetic engine fixture tests input plumbing,
not the waveform. The Designer form does not expose a seed control, and the
Voices-tab `design` type draws per line, so neither gives a character one
reproducible voice on its own. Setup → "Reproducible takes" derives a per-line
seed from the text, which reproduces a take but still changes the voice as the
text changes.

**Target — extend to the LLM path: same seed, same model, same script output.**

---

### 3.5 Finish the 2026-10-20 source-review remediation

> **What this is.** Resolve the retained bugs, improvements and test gaps from
> the repository-owner-requested source review in small, testable batches.
>
> **Why it matters.** The reviewed paths can lose saved data, keep obsolete
> audio marked current, fail recovery, or report unreliable experiment results.
>
> **Why this is reachable.** The findings have concrete source/caller evidence
> and isolated reproductions or clearly stated investigation preconditions.
> The work is divided into ten scoped batches, preserving the app's existing
> safety mechanisms rather than requiring a rewrite.

**Metric** — accepted disposition of each of the 58 execution tasks, with all
41 findings, 16 enhancement observations and 13 test gaps accounted for.
A bug needs a merged fix and its regression evidence, or a concrete
refutation/duplicate/obsolete disposition; filing or closing an issue alone
is not a successful result. The one plausible claim is an investigation.

**Probe** — [tracker #1366](https://github.com/on22s/alexandria-audiobook2/issues/1366), linked batch PRs and
exact tested commits, reconciled against the
[ten-batch task plan](docs/remediation/audit_20261020_plan.md).

**Current — MET, 2026-10-20.** All 58 execution tasks have accepted merged dispositions across eleven implementation PRs. All 41 findings, 16 observations and 13 test gaps retain their original mappings (70 review entries, 13 gap owners); zero tasks are undisposed. F031 was reproduced beyond the protected active-file lock. The three dated-tooling tasks use the plan-authorized archival/current-runner contracts; no historical measurement was rewritten. The acceptance ledger links every tested head, verified merged-tree provenance and successful exact-head CI. Final reconciliation acceptance requires the local eight-gate release and all eight published-head CI checks, including 22 real SDK/finite-provider checks on each of Linux, Windows and macOS.

Actual Linux ROCm validation covered all 84 distinct API cases across an 82-pass/two-prerequisite-skip full-suite run plus both original functions run separately with actual prerequisites. Annotation/review preserved all 263 ordered source words, nine CustomVoice chunks completed, MP3/M4B/Audacity artifacts were verified, and CPU ASR recovered 261/263 words while rejecting silence. Current grouping produces exactly the same nine real generation inputs; unchanged model/publication functions retain that evidence. Changed grouping, chapter selection and retained-output integrity have current-source regressions and real export replay: exact cold/cached bytes/offsets, decoder-omission refusal, rejection of same-size corrupted or unverifiable retained files, and selected-file regeneration to the exact original bytes. Human listening remains unrun: no auditory or whole-book quality verdict is claimed. No original task requires a subjective listening metric. The live application checkout, environment and other jobs were preserved.

**Target — MET.** Zero undisposed execution tasks. See [acceptance ledger](docs/remediation/audit_20261020_acceptance.json) and [source/runtime receipt](docs/remediation/audit_20261020_runtime_receipt.json). The final reconciliation PR must pass its exact-head acceptance gates before merge.

**Final combined-source qualification.** Final combined-source ./ready.sh passed all eight gates in 906.521s: 8,710 exact inventoried unit tests with zero skips and 72 quick API passes with zero failures and 12 explicit full-inference exclusions. Validated tree: 9b9ab7e27713b5381c0ffad57b4f6604b2fed39c. All 8,523 original method IDs and every accepted batch inventory remain retained (187 additional IDs). Current chapter/output/spoken/input-safety and SDK/finite-provider checks passed 72 tests in 27.202s without skips. All 58 child acceptance sections and closed states were freshly verified against eleven merged implementation PRs. PR1463 has explicit disjoint-merge provenance: all 13 archival file blobs equal tested head 7d8dd22b; all remaining blobs equal independently checked PR1466 main e00921cb. No whole-tree identity to the older archival head is claimed. Final reconciliation merge requires all eight published-head checks SUCCESS, including 22 native SDK/finite-provider tests without skips on each of Linux, Windows and macOS. Human listening remains unrun; no subjective quality result is inferred.

**Proposed-merge qualification boundary.** The final local release above qualifies the reconciliation changes on base42ea (8,710 units). Accepted PR1468 subsequently adds ten heading regressions (8,720 inventory); all eight upstream checks succeeded. Fresh actual-source grouping/chapter comparison and real selected export replay still preserve the nine recorded generation inputs, chapter boundaries, selected bytes and offsets; ten current heading cases pass. The final PR workflows use the proposed merge checkout. Acceptance requires recording its checkout SHA/tree, all8,720 unit IDs and native22-case results, then matching that checked tree to the actual merged tree. This records the newer accepted source without relabelling the earlier local release or model run.

**Refreshed source-role merge qualification.** Accepted PR1469 then added15 source-chapter-role regressions (8,735 inventory). The first proposed-merge run remains a passed8,720-unit/zero-skip and native22each3OS record; the premerge guard refused changed main before mutation. On accepted df69a6f5, all15 new role tests pass. Actual annotated source rebuilds into the same nine generation inputs; chapter_origin is additional metadata excluded from those inputs. The fresh role-aware real-media replay preserves smart boundaries, selected bytes/offsets and decoder-omission refusal while leaving all source audio unchanged. Refreshed CI must test all8,735 methods and22 native cases per OS on the new proposed merge checkout and its exact tree must match the final merge. Local reconciliation code/test files remain byte-identical to the already-passed8,710-unit Ready source; only these source-bound bookkeeping receipts changed.

**Historical execution record (earlier states, retained):**

> **Batch10 integration record — 2026-10-20.** Current Batch10 candidate is integrated with newly accepted PR1457 main e6b87326180d16e671320a495ab278afdb4ab1f4, which rejects non-finite external-provider PCM and adds two unit methods (inventory8,672). The earlier8670-unit/all8gates861.826s release and unpublished local commit a3145e608c497fa7787e47cdfe562189c8da9c16 remain preserved as prior-main evidence,not current qualification. The13-file archival candidate was preserved by commit/ref and a verified112825-byte binary patch,then reapplied cleanly atop freshly fetched main. All38archival preservation bytes remain identical;both CPU-only characterizations reran on this new accepted source. No dated producer or existing scientific output changed. Fresh combined controls and ./ready.sh/exact-head CI/merge are required again.55/58accepted;three archival tasks remain in progress. Native model/API/fidelity/ASR results on accepted08source remain separately recorded;current-main runtime qualification is pending after the new finite-audio guard. Human listening request remains pending.
>
> **Current accepted state — 2026-10-20.** **55/58 tasks accepted; three remain.** Accepted via PR #1454, merged as f6f97a279305f36536c3dafc80391571379eb272, tree-identical to tested head 95ee2ec192d2745501981b1003e7628053504fd3 (tree 81ca0bfd55c5dfed538f5d65cd07d7926a6eb706). All nine exact-head CI checks passed: three unit shards, the inventory aggregate, Windows ownership, native SDK lifetime on Linux/Windows/macOS and macOS subprocess prerequisites. Native SDK suites each passed 20 tests with zero skips. Local quick release passed 8,670 units with zero skips, 72 API checks with zero failures and 12 explicit full-inference exclusions, and all eight gates in 852.390s. Combined targeted checks passed 428 distinct tests without skips. Normal hooks preserved the committed tree; only three bookkeeping documents changed after the release gate. All five issue acceptance bodies/checklists verified closed. 55/58 accepted; three historical tasks remain. Full GPU/TTS/LLM inference, real GPU concurrency and listening remain unrun global gates; these native ownership/SDK checks do not certify the whole product on every OS.
>
> **Batch 10 in progress.** Archival disposition implemented against freshly fetched accepted main f6f97a279305f36536c3dafc80391571379eb272; no original producer or dated scientific output is modified. The central catalog accounts for all 18 E14 observations across 17 actual scripts, preserving the 038-13 citation correction. Adjacent notices and the existing Thunder report clarify historical entry points and the frozen ECAPA runtime. A 38-file preservation manifest binds original producers and verifier evidence. CPU-only original-tail readiness/cwd/exit-status and exact frozen AST differing-model-bytes characterizations reran on this main. No server/model/voice campaign was run. Existing shared-stage/queue/cache controls and full Ready/exact-head CI/merge remain to be qualified. No Batch10 task accepted yet; 55/58 remain accepted. See the [archival boundary](docs/remediation/audit_20261020_historical.md). The overall goal remains open for merged archival dispositions and required final-source model/listening validation.
>
> **Review baseline — 2026-10-20.** Review of main
> `4c31e52c39cb3a1c81cc4cac03bf4ae9d5e2a96d` retained 40 confirmed findings, one
> plausible finding, 16 enhancement observations and 13 test gaps. All are mapped
> to 58 child issues; **0/58 execution tasks are complete** at plan creation.
> The 192 passing targeted review tests do not establish a complete release,
> GPU/model, native-platform or listening pass.
>
> **Accepted — Batch 01, 2026-10-20.** [PR #1426](https://github.com/on22s/alexandria-audiobook2/pull/1426)
> merged as `b50f014092dbed90d782747a763bc483362e19b5`, with tested head
> `c9a31073979d9787eaa9aacf13156a62fa622cc5`. **4/58 tasks accepted; 54 remain.**
> All six exact-head CI gates passed, including the complete unit inventory and
> native Windows resource/subprocess checks. Local quick release passed 8,546
> unit tests and 72 API checks with 12 expected full-mode exclusions; the combined
> targeted run passed 238 tests. GPU/model/listening and complete native macOS
> qualification are unrun and are not claimed by these control-plane regressions.
>
> **Accepted — Batch 02, 2026-10-20.** [PR #1428](https://github.com/on22s/alexandria-audiobook2/pull/1428)
> merged as `33d3111ab87245c0e75937d31eada4e5e391280c`, tested head
> `46ad293ba91f735c703cebefd155dbdeeb9884dd`; the trees are identical.
> **11/58 tasks accepted; 47 remain.** All six exact-head CI checks passed,
> including complete unit-inventory aggregation, native Windows ownership and
> macOS prerequisites. Local quick release passed 8,564 unit tests without unit
> skips and 72 API checks with 12 explicit full-mode exclusions; development
> validation included 387 distinct targeted regressions. No GPU/model/listening
> or full native-platform qualification is inferred from these CPU checks.
>
> **Accepted — Batch 04, 2026-10-20.** [PR #1429](https://github.com/on22s/alexandria-audiobook2/pull/1429)
> merged as `0dd5e8465c4d96a31cd526f5ba3cc2b195a36927`, tested head
> `08c140e61ad6bf0d16160ff48b160e07d5c0f079`; the trees are identical.
> **16/58 tasks accepted; 42 remain.** All eight exact-head CI checks passed:
> three unit shards, the complete-inventory aggregate, native Windows ownership
> and three OS reports-checkJs candidates. Local quick release passed 8,570
> unit tests without unit skips and 72 API checks with 12 explicit full-mode
> exclusions, plus 115 distinct targeted CPU/Node checks. Full native-platform,
> GPU/model and listening qualifications are unrun.
>
> **Batch 03 partial acceptance — 2026-10-20.** Six audio tasks merged in
> PR #1431 as `f94ad7745d5b78745d875f74dd18153e9c1f0226`, with a tree identical
> to tested integrated head `56a4bcfc040661184c5ceccdbe2e5656d63439f2`. All five
> exact-head CI gates passed. The initial audio quick gate passed 8,581 unit
> tests; the combined Batch03/accepted Batch05 gate passed 8,594 without unit
> skips, 72 API checks without failures and12 explicit full-mode exclusions,
> plus all eight gates. Development proof includes288 targeted CPU checks,
> native CPU RNG draws, strict reference bytes and frame-exact native PCM/ZIP
> exports; model/provider/score callbacks and final M4B compression use bounded
> fixtures. GPU/model/listening and full native-platform qualification are unrun.
> F028/#1382 remains open for its separate worker-lifetime PR; all seven Batch03
> tasks remain required. **27/58 accepted; 31 remain.**
>
> **Batch 05 progress — 2026-10-20.** Five experiment recovery/input-identity
> fixes have passed 206 targeted CPU checks. Real CLI fixtures cover cross-phase
> cascade refusal, unanswered-only checkpoint recovery, ZIP-bound extraction and
> arm caches, an explicitly selected paired serving run, and seed/source/adapter/
> synthesis-bound drift audio with per-WAV integrity receipts. Required quick
> release passed 8,583 unit tests without unit skips, 72 API checks without
> failures and 12 explicit full-mode exclusions, plus all eight release gates.
> All five exact-head CI gates passed. PR #1430 merged as
> `3a4a0dde477d0daaa38962c20f3284b858f4a3d4`; its tree matches tested head
> `5ccc085c460c23d1ad7749b8c4e1d5dd6ca70d9a`. No model/training/listening
> quality is inferred from CPU callbacks. **21/58 accepted; 37 remain.**
>
> **Batch 06 accepted — 2026-10-20.** PR #1432 merged by the repository owner
> as `d74e11bff8ab3d2116c004f349e56d0be271babd`; its tree matches tested head
> `8e7e8b6bd849cef806fbdaaea197a6566c58d86b`. All five exact-head CI checks
> passed. Local quick verification passed8,606 unit tests without unit skips,
> 72 API checks without failures and12 explicit full-mode exclusions, plus all8
> gates(867.009 seconds).80 targeted CPU checks plus4 navigation checks include
> actual diagnostic CLIs, native CSV/ZIP/PCM and independent exact probabilities.
> GPU/model/training/listening and complete native-platform qualifications are
> unrun. The eight child issues have verified merged evidence. **35/58 accepted;
> 23 remain.**
>
> **F028 worker lifetime progress — 2026-10-20.** The engine now shares a fixed
> application pool and cached SDK clients in owned interpreters. Submission
> cancellation removes queued work; deadlines stop/reap SDK construction and
> prediction, while completion timestamps protect timely later results. Engine
> reset and parent exit retain ownership and prior published audio. Clone uploads
> have private owned copies; a failed stop retains their bytes and fences new
> admission until reaping succeeds. Development verification passed118 targeted
> CPU checks, including native SDK-shaped non-daemon stalls and normal/abrupt
> parent exit, plus a native HTTP stall in the installed Gradio SDK. Required
> quick release passed8,613 unit tests without unit skips,72 API passes and12
> explicit full-mode exclusions, plus all8 gates. Exact published-head native
> three-platform CI and merge remain pending; F028/T02 is not accepted.
> Remote inference cancellation remains provider-dependent. No GPU/model/listening
> or complete native-platform qualification is inferred. **35/58 accepted; 23 remain.**
>
> **F028 Windows qualification repair — 2026-10-20.** Initial native Linux and
> macOS checks passed19 cases; Windows failed on the graceful taskkill path for
> the headless SDK. The SDK-specific stop now terminates its admitted Windows Job
> and checks zero membership plus a bounded root wait. API failures or unproven
> termination retain ownership and files. All119 targeted CPU cases plus4 navigation
> checks passed. The integrated `./ready.sh` quick gate on accepted Batch06 main
> passed8,626 unit tests with zero unit skips,72 API passes and12 explicit
> full-mode exclusions; all8 gates passed in881.726 seconds. Renewed exact-head
> native Windows/macOS/Linux checks and merge remain pending.
> No Windows or F028 acceptance is claimed. **35/58 accepted; 23 remain.**
>
> **Batch06 accepted reconciliation — 2026-10-20.** PR #1432 merged by the
> repository owner as `d74e11bff8ab3d2116c004f349e56d0be271babd`, with a tree
> identical to tested head `8e7e8b6bd849cef806fbdaaea197a6566c58d86b`. All five
> exact-head CI checks passed. Local quick release passed8,606 unit tests without
> unit skips,72 API passes and12 explicit full-mode exclusions; all8 gates passed
> in867.009s.80 targeted CPU checks plus4 navigation checks passed. All eight
> child checklists have verified merged evidence. GPU/model/training/listening and
> full product-native qualifications remain unrun. **35/58 accepted;23 remain.**
>
> **Batch07 verification progress — 2026-10-20.** All seven failures were
> reproduced on freshly fetched accepted main `d74e11bf` before repair.210
> distinct targeted CPU tests now pass, including17 new regression methods. The
> trait hook preserves product traits, alias folding and kept-answer flags;
> single-adapter pitch selection validates counts and empty pools; selectivity and
> roster reports retain nullable statistics and print n/a for absent denominators.
> Both optional diagnostics use the current constructor's intended segmentation
> modes; the two-by-two runner initializes its repository paths before loading
> inputs. Dirty-run patch capture checks tracked/untracked diffs and producer
> status, writes a private temporary patch, publishes by rename, and reports
> UNSAVED on capture/write/publication failures. Native binary and odd-name
> restoration plus existing queue ownership/VRAM/refusal controls remain covered.
> Model/provider callbacks are synthetic where stated. Required `./ready.sh` quick
> passed8,623 unit tests with zero unit skips,72 API passes without failures and12
> explicit full-mode exclusions; all8 gates passed in868.979 seconds. Exact
> published-head CI and merge remain pending; no Batch07 task is accepted.
> GPU/model/listening and full native-platform qualifications remain unrun.
>
> **Batch03 completed — F028 accepted, 2026-10-20.** F028 PR #1433 merged by the
> repository owner as `e37a69e62f0db28e1c2e9fdb9250dc550bb18169`, with a tree
> identical to tested head `34c858a47be2fe91cdebe712ba38d56d4f400c01`. All eight
> exact-head CI checks passed, including20 selected SDK/engine lifetime cases on
> native Windows, macOS and Linux. Local quick release passed8,626 unit tests
> without unit skips,72 API passes with zero failures and12 explicit full-mode
> exclusions; all8 gates passed881.726s.119 targeted CPU checks plus4 navigation
> checks passed. The initial Windows shutdown failure and a macOS runner-capacity
> cancellation remain recorded; the repaired revision passed before acceptance.
> All seven Batch03 tasks are now accepted. Remote inference cancellation remains
> provider-dependent; GPU/model/listening and full product-native qualifications
> remain unrun. **36/58 accepted;22 remain.**
>
> **Batch07 integrated qualification — 2026-10-20.** PR #1447 integrated against accepted F028 main e37a69e62f0db28e1c2e9fdb9250dc550bb18169. Fresh combined ./ready.sh quick passed8643 unit tests with zero unit skips,72 API passes/zero failures and12 explicit full-mode exclusions;all8 gates passed859.861s. 234 distinct targeted checks passed(230 CPU plus4 navigation);all17 new methods remain inventoried. The original8623-unit gate remains historical evidence. Both prose/task conflicts are reconciled; implementation paths merged cleanly and the derived inventory was rebuilt. New exact published-head CI and merge remain pending;no Batch07 task accepted. GPU/model/listening/full native-platform qualification unrun.36/58 accepted;22 remain.
>
> **Batch06 accepted reconciliation — 2026-10-20.** PR #1432 merged by the
> repository owner as `d74e11bff8ab3d2116c004f349e56d0be271babd`, with a tree
> identical to tested head `8e7e8b6bd849cef806fbdaaea197a6566c58d86b`. All five
> exact-head CI checks passed. Local quick release passed8,606 unit tests without
> unit skips,72 API passes and12 explicit full-mode exclusions; all8 gates passed
> in867.009s.80 targeted CPU checks plus4 navigation checks passed. All eight
> child checklists have verified merged evidence. GPU/model/training/listening and
> full product-native qualifications remain unrun. **35/58 accepted;23 remain.**
>
> **Batch09 verification progress — 2026-10-20.** All seven Batch09 tasks have
> development fixes on freshly fetched accepted main d74e11bf.218 distinct
> targeted CPU tests plus4 navigation tests passed with zero skips.11 new methods
> cover deletion guards, detector-error telemetry, native ZIP/PCM cleanup, ETA and
> post-write purge outcomes. Five scoped mutations remained false-green under the
> old tests, are rejected by the hardened tests and pass again after
> restoration.95 unittest.main guards moved to file end; non-guard AST bodies
> unchanged; direct module execution matches inventoried IDs (13 training
> benchmark/16 production audio/10 API-summary tests). Required release/exact-head
> CI/merge pending; no task accepted. GPU/model/listening/full native-platform
> qualification unrun.
>
> **Batch07 accepted reconciliation — 2026-10-20.** Accepted via PR1447,merged as b48669b18ed9f4f026311a947f9f88158832e1c3,tree-identical to tested headf3fb0a9b98d7be7be6ec17381435cbc098f05862. All5 exact-head CI checks passed. Combined quick8643unit0skip/72API0failed12explicitfull-modeexclusions/all8gates859.861s. 234distincttargetedchecks(230CPU+4navigation),plus4navigationafterbookkeeping. Seven child acceptance checklists verified CLOSED. GPU/model/listening/full product-native qualification unrun.43/58accepted;15remain.
>
> **Batch09 integration qualification — 2026-10-20.** All seven Batch09 tasks have development fixes on freshly fetched accepted main d74e11bf.218 distinct targeted CPU tests plus4 navigation tests passed with zero skips.11 new methods cover deletion guards, detector-error telemetry, native ZIP/PCM cleanup, ETA and post-write purge outcomes. Five scoped mutations remained false-green under the old tests, are rejected by the hardened tests and pass again after restoration.95 unittest.main guards moved to file end; non-guard AST bodies unchanged; direct module execution matches inventoried IDs (13 training benchmark/16 production audio/10 API-summary tests). Required release/exact-head CI/merge pending; no task accepted. GPU/model/listening/full native-platform qualification unrun. Original d74-based quick release subsequently passed8617 unit0skip/72API0failed12explicitexclusions/all8gates856.810s. Now integrated against accepted F028+Batch07 main b48669b18ed9f4f026311a947f9f88158832e1c3;code applied cleanly and two shared tracking conflicts reconciled. Combined259 distinct targeted checks passed with zero skips in23.692s,including the accepted external SDK/engine lifetime and Batch07 regressions. Five scoped mutations again stayed false-green under the old tests,were rejected by hardened tests,and passed after restoration. All95 guard placements preserve the expected non-guard AST bodies;direct13/16/10 test modules again match exact inventory IDs. New combined release/exact-head CI/merge pending;no Batch09 task accepted.
>
> **Batch09 combined release qualification — 2026-10-20.** All seven Batch09 failures/test gaps were reproduced before repair on accepted d74e11bf. Integrated against accepted main b48669b18ed9f4f026311a947f9f88158832e1c3. 259 distinct targeted checks passed23.692s/zero skips,including accepted external SDK/engine and Batch07 controls. Five scoped mutations stayed false-green under old tests,were rejected by hardened tests,and passed after restoration. 95 unittest.main guards are at file end with the expected non-guard AST bodies preserved;direct13/16/10 benchmark/production-audio/API modules exactly match inventory IDs. Fresh combined ./ready.sh quick passed8654 unit tests with zero unit skips,72 API passes/zero failures and12 explicit full-mode exclusions;all8 gates passed888.126s. Exact published-head CI and merge pending;no Batch09 task accepted.43/58accepted;15remain. GPU/model/listening/full product-native qualification unrun. No real Hub assets modified.
>
> **Batch09 native CI probe repair — 2026-10-20.** PR1453 first exact-head CI attempt failed one existing Linux process-liveness probe with ProcessLookupError/ESRCH while reading /proc after a real child exited. The helper was unchanged from accepted main; a passing base run does not refute this observed exit race. Deterministic ESRCH reproduction fails before repair. The probe now classifies ESRCH/ENOENT as exited while permission errors still raise and a real current process remains live. Native wrapper signal/lease controls and a fresh full release are being rerun before the next commit;previous8654-unit/888.126s release remains historical,not proof for this added regression. No Batch09 task accepted;43/58accepted15remain.
>
> **Batch09 repaired combined release — 2026-10-20.** PR1453 combined candidate includes a native /proc exit-race probe repair:ENOENT/ESRCH report an exited process,while permission errors still raise and actual live PID remains live. The first exact-head CI failure and its passing base report are preserved;the same helper was present on the base. Deterministic before/after controls reproduce the observed race.267 distinct targeted checks passed48.279s without skips,including real signal-tree/lease controls;12 focused ownership checks passed24.720s. Five mutation controls and direct13/16/10 inventory parity remain covered;95 relocated guards preserve expected AST bodies. Fresh ./ready.sh quick passed8655 unit tests without skips,72API passes/zero failures/12explicit full-mode exclusions and all8gates in851.436s. Validated treed2220060a98e34c2b8bde49a607c4c6c9b54b1b1. Only bookkeeping changes follow this gate;new published-head CI and merge pending.43/58accepted15remain;no Batch09 task accepted. Full product-native/GPU/model/listening qualification unrun. Private ROCm-runtime quick API preflight separately passed72/0/12;not a full-inference pass.
>
> **Batch08 development qualification — 2026-10-20.** All five Batch08 enhancements are implemented for qualification on accepted main b48669b18ed9f4f026311a947f9f88158832e1c3. The owner approved one bounded initial legacy MP3 timing scan for E06. Content-bound timing facts preserve trim/frame offsets; first indexing holds one source clip at a time with owned disk snapshots. Later cold chapter-output selection decodes only the selected sources. Changed encoded bytes (including restored size/mtime), decoder/trim policy, corrupt facts, missing/repaired audio, cancellation and source changes during staging are covered. Strong source identities also protect changed-only reuse and preview parity. 171 distinct targeted tests passed7.730s with zero skips;14 new methods. Native MP3 measurement:24 clips, first scan24 decodes/~0.694s versus baseline~0.689s; later cold-output selected export1 decode/~0.039s versus24/~0.677s. Selected output bytes, offsets and all source bytes identical. Python peak allocations first scan491414B versus2551042B,not process RSS. Preview zero PCM decodes versus24. Tiny WAV timings show hashing overhead;no universal speed claim. Designer1MiBcopy/50ms latency injection:old ping~53/51ms,new1.197/.678ms while mutation pending. CPU-only word timing keeps task/foreign ownership and cancellation until worker exits;actual ffmpeg/provider --no-gpu command checked with synthetic ASR. Complete retention scans beyond500 UI rows. Ready, exact-head CI and merge pending;no Batch08 task accepted. GPU/model/listening/full product-native qualification unrun.
>
> **Batch08 native CPU and resident-memory evidence — 2026-10-20.** Additional native development evidence: actual cached whisper.cpp Small.en through the candidate word-timing route returned 7 mapped spans in 5.293892s; cache hit 0.003499s; unrelated ping 0.000710s while pending. Exact fresh/cache-hit chunk and audio bytes preserved;CPU-only lease and zero GPU-lock acquisitions verified. The unrelated GPU-running flag was simulated;no real GPU-concurrency or pronunciation/listening certification is claimed. A separate Linux fresh-process workload of40 native PCM16 mono WAVs (~60s each at24kHz),last selected,measured initial ru_maxrss 171572KiB accepted versus58468KiB candidate;before-export high-water marks were59152/53100KiB. Live decoded sources40 versus1 during initial scan;later cold-output selection40 versus1 decode. Waveform bytes,offsets andsourcebytes identical. Initial WAV time0.041422s versus0.347160s:strong identity hashes cost time on this workload;this is a memory improvement,not a universal latency improvement. Second RSS readings are cumulative process high-water marks. Final combined release/CI/merge remain pending.
>
> **Batch08 decoder recovery qualification — 2026-10-20.** Latest Batch08 targeted qualification after fixing a newly introduced cache edge case:172 distinct tests passed7.821s without skips;15 new methods. A transient decoder failure on existing unchanged bytes must be retried on a later export instead of becoming a permanent omission. The added deterministic regression fails before repair and passes afterward. Valid cached facts retain selected-only decoding;missing/unreadable encoded paths remain rechecked by input identity,while existing inputs whose decoding failed receive a fresh admission attempt. Native9-method timing-cache controls passed. Native MP3 cost/output parity was rerun after this policy change;the earlier measurement table is preserved as historical. Source hashing,publication cancellation/rollback and exact source/offset/waveform controls remain intact. Full combined Ready,new exact-head CI and merge pending;no Batch08 acceptance.
>
> **Batch08 hash mutation control — 2026-10-20.** The latest172-test run passed7.821s after strengthening the content-identity regression to freeze every filesystem version field for the changed source. A separate mutation replacing real content digests with a constant is rejected;restored hashing passes. Thus the regression verifies content binding independently of Linux ctime. Nine timing-cache tests pass;15 new methods remain. No additional source change follows the transient-decoder recovery fix.
>
> **Batch09 accepted reconciliation — 2026-10-20.** Accepted via PR1453,merged as 08312868514f11986e28aff57534a3421ed80219,tree-identical to tested headc0eea53488624440826538aaa6243cba1ecbe03a. All5 exact-head CI checks passed. Fresh repaired quick release8655units/zero skips,72APIpasses/zero failures/12explicit full-inference exclusions;all8gates851.436s.267distincttargeted checks passed48.279s,12focused native ownership checks passed24.720s,4navigation checks after bookkeeping. Initial native /proc exit-race failure and its passing base report preserved;deterministic ESRCH/ENOENT/permission/live-PID controls now pass. Five mutation controls/direct13/16/10inventoryparity/95guard relocations retained. Seven child issues1415–1421 acceptance bodies/checklists verified CLOSED.50/58accepted;8remain. Full GPU/TTS/LLM/listening and complete product-native qualification unrun.
>
> **Batch08 accepted-main integration — 2026-10-20.** Batch08 current indexed-export/decoder-recovery/content-hash candidate preserved as treec53f108caae307d29f52fc0011f3f04fb93d9f36 and117601-byte binary patchSHA25600bd3d6706a12575061ccbb5a64e9f39b299f2e0a108f2d544675b0d0ba5b3ff;reverse-apply check passed. Now integrated with accepted Batch09 main08312868514f11986e28aff57534a3421ed80219. Canonical main07history retained;all seven09acceptances backfilled,all five08tasks remain in progress.50resolved/5in_progress/3open. Previous172-target/realCPUASR/RSS/MP3 development proofs retained with their exact workload limits;new combined targets/inventory/Ready/CI/merge pending. No Batch08 task accepted.
>
> **Batch08 integrated development qualification — 2026-10-20.** Integrated against accepted PR1453 main08312868514f11986e28aff57534a3421ed80219;all14 Batch08 source/test blobs match preserved development treec53f108caae307d29f52fc0011f3f04fb93d9f36.428 distinct combined targeted tests passed56.080s with zero skips,including accepted09native signal/SDK/guard controls and08ownership/export/retention tests. Inventory8670=accepted8655+15new methods. All58tasks/70entries/13gapowners remain mapped;50resolved5in_progress3open. New native MP3 measurement on this accepted base:24clips;initial indexing24decodes,maxlive1,0.704015s versus accepted24/maxlive24/0.674747s;subsequent cold-output selection1decode/0.040653s versus24/0.696350s. Allselected output/sourcebytes andoffsets identical;changed-only valid-index selection0decodes. Separate40-minute native WAV fresh-process peakRSS171412KiB accepted versus56108KiB candidate(before-export highwater59544/53032KiB),maxlive40vs1;hashcostinitial0.045114svs0.332875s explicitly recorded. RSS excludes filesystem cache/child processes and second readings are cumulative highwater. Designer1MiBcopy/50ms latency injection on accepted base:ping53.878/51.377ms old versus1.196/.628ms candidate while mutation pending,transaction~51ms unchanged. Actual cached Small.en native CPU ASR through integrated route passed4.842960s,fresh/cache-hit chunk andaudio bytes preserved,ping0.000723s while pending,cache0.003258s,7mappedspans,CPUlease/zeroGPUlock acquisitions. GPU-runningflag is simulated;noactualGPUconcurrency/synthesis/pronunciation/listeningqualification. Strong content-hash mutation fails withconstantdigests evenwhenallfileversionfieldsarefrozen;restoredhashpasses. Existing undecodable bytes receivefreshadmission,recoveringtransient failures. Fresh full Ready/exact-headCI/merge pending;no08taskaccepted.
>
> **Batch08 combined release qualification — 2026-10-20.** Batch08 is integrated with accepted main 08312868514f11986e28aff57534a3421ed80219. The required ./ready.sh quick release passed all eight gates in 852.390s: 8,670 unit tests with zero unit skips, 72 API passes, zero API failures and 12 explicit full-inference exclusions. The validated tree is 8e56d12a56a4679bcb0a702df346d874b2a1f415. The combined targeted suite passed 428 distinct tests in 56.080s without skips; 15 new methods remain inventoried. The owner-approved legacy indexing scan, selected-only decoding of valid indexed clips, exact offsets and waveform bytes, transient decoder recovery, strong source hashes, atomic staging and cancellation are covered. A content-hash mutation is rejected even when all filesystem version fields are held unchanged.
>
> Native MP3 cost measurement uses 24 fixed clips: the first bounded scan decodes 24 while retaining one source at a time; a later cold-output selection decodes one in 40.653ms versus 24 in 696.350ms. Output and input bytes and book-wide offsets are identical. A separate 40-minute native WAV fixture measured peak resident memory of 171412KiB for accepted main versus 56108KiB for the candidate. Its initial latency increases from 45.114ms to 332.875ms because identity hashing costs time. This is a measured memory improvement, not a universal latency claim. RSS and Python allocations are recorded separately. Designer copy/lock transactions preserve rollback while unrelated pings respond in 1.196/0.628ms versus 53.878/51.377ms in the fixed cold/warm workload; the transaction still takes about 51ms. Complete retention maintenance is independent of the 500-row UI cap.
>
> The actual cached Small.en CPU ASR passed through the integrated word-timing route in 4.842960s; cache hit 0.003258s, concurrent ping 0.000723s and 7 mapped spans. The CPU task lease, zero GPU-lock acquisitions and immediate fresh/cache-hit input-byte preservation are verified. The unrelated GPU-running flag is simulated; actual GPU concurrency, TTS/LLM inference, listening and complete product-native qualification are not established by these fixtures. New exact-head CI and merge are pending. No Batch08 task is accepted yet: 50/58 accepted, eight remain.
>
> **Batch10 development verification — 2026-10-20.** Development verification passed 55 existing shared-stage, commit-failure, queue-inspection, ECAPA-helper and navigation tests in 17.336s without skips; 38 preservation hashes and both reproducible characterization receipts match. No new application test or producer is introduced. Full Ready, exact-head CI and merge remain pending.
>
>
>
> **Batch10 release qualification — 2026-10-20.** Fresh ./ready.sh quick release passed all eight gates in 861.826s, including 8,670 exact inventoried unit tests with zero skips and 72 API passes, zero failures and 12 explicit full-inference exclusions. Validated tree: f3ac91c9748a5364a1069aeeab51f9bdbd7d3e65. The 55 focused shared-stage/queue/ECAPA/navigation tests passed in 17.336s with zero skips. All 38 preservation hashes and the two rerun CPU-only characterization receipts match accepted main f6f97a279305f36536c3dafc80391571379eb272. There are no changes to application/queue code, original producers, historical verification outputs, the frozen self-hashed verifier or guard exemption lists. Exact published-head CI and merged archival acceptance remain pending. 55/58 tasks are accepted; three Batch10 tasks remain in progress. Real-model runtime validation is recorded separately; this archival gate is not a listening or scientific-result recertification.
>
>
> **Independent runtime qualification — 2026-10-20.** Independent runtime qualification against accepted PR1454 source completed actual cached local-Qwen annotation/review and nine CustomVoice speech chunks on a public excerpt. All263ordered source words match script and chunks exactly;all chunks and MP3/M4B/Audacity artifact/media checks pass. The original full API report is82passes/zero failures/two explicit prerequisite skips;the two original skipped cases passed separately with uploaded source and an owned live local LLM. They remain separately recorded rather than relabelled as one84-pass run. CPU whisper.cpp recovered261/263words(99.24%);a silent-audio control recalls0/8words versus8/8for the valid short sample. Human listening observation and final main ledger publication remain pending. This small smoke does not establish whole-book prosody or the separate1090typical performance gate. Native Linux/Windows/macOS SDK ownership evidence is carried only with relevant-source identity. The live checkout and copied adapter source inputs remain unchanged.
>
>
> **Batch10 integrated development controls.** Fresh combined qualification on accepted PR1457 passed96distinct existing shared-stage/queue/ECAPA/navigation/finite-audio/training-metadata checks in18.849s with zero skips. The current unit inventory is8,672. Full Ready and published-head CI/merge remain pending.
>
> **Batch10 current-main release qualification — 2026-10-20.** Fresh ./ready.sh quick release passed all eight gates in 870.999s: 8,672 exact inventoried unit tests with zero skips, and 72 API passes with zero failures and 12 explicit full-inference exclusions. Validated tree: 52d73c202c6fa538288c16ae8b064b9ab8afea44. The 96 focused shared-stage, queue, ECAPA, navigation, finite-audio and metadata tests passed in 18.849s without skips. All 38 preservation hashes and both rerun CPU-only characterizations match accepted main e6b87326180d16e671320a495ab278afdb4ab1f4. Application and queue code, original producers, dated verification outputs, the frozen self-hashed verifier and guard exemptions are unchanged. Published-head CI and merged archival acceptance remain pending; 55/58 tasks are accepted and three Batch10 tasks remain in progress. Independent actual ROCm validation on the same application source preserved all 263 ordered words, completed nine CustomVoice chunks and verified MP3, M4B and Audacity exports. The original full API report remains 82 passes, zero failures and two prerequisite skips. Those two original unmodified functions passed separately with an uploaded source and an owned local LLM, covering 84 distinct API cases across runs. CPU ASR recovered 260/263 words (98.86%) and rejected silent audio. Human listening feedback and final native/ledger reconciliation remain pending. This small excerpt tests functionality; whole-book prosody, the separate #1090 typical performance gate and historical scientific-result recertification are outside this validation.
>
> **Target — OPEN.** Zero undisposed execution tasks, with the required
> regressions and platform/model checks recorded on the exact merged revisions.
> Work in Batches 01–10: data/ownership first; LLM recovery and audio correctness
> next; experiment identity, metrics and diagnostics after that; performance,
> test hardening and historical-runner boundaries last. Each batch has its own
> issue checklist, dependencies and acceptance gate. Preserve GPU locks, VRAM
> checks, atomic publication, retries, cancellation and fidelity guards. A blocked
> required validation keeps its task open. Unverified model flags are excluded.
>
> ---
>
>
> **Current publication-path integration.** The archival PR now includes accepted main22b0de7f85caccf6ebd8fae55e6df9c41ab3d3a3 through a normal pending merge. PR1462 changes chunk publication to retain prior audio when metadata persistence fails and adds nine test methods,bringing the inventory to8,681. The previously qualified/published5a2e3d03 head and its five successful CI checks remain preserved as prior-main evidence. All38historical preservation files remain byte-identical. Fresh combined publication/journal/UI/stage/queue/ECAPA/audio controls passed119distinct tests in30.928s with zero skips. The new full release and merged-head CI are pending;55/58tasks remain accepted. Actual model/API validation is being repeated against the current publication path;no live checkout or existing GPU job is changed.
>
>
> **Qualified publication-source archival candidate.** Current publication-source ./ready.sh passed all eight gates in 886.198s: 8,681 exact inventoried unit tests with zero skips and 72 API passes with zero failures and 12 explicit full-inference exclusions. Validated tree: bf0faa82918deefde56d8f2ba293f8fbb3472f7f. The 119 combined publication, journal, UI, stage, queue, ECAPA, audio and metadata checks passed in 30.928s without skips. All 38 historical preservation hashes remain exact; both CPU-only characterizations were rerun against accepted main 22b0de7f85caccf6ebd8fae55e6df9c41ab3d3a3. The archival change adds no application or queue behavior and changes no dated producer, verification output or guard exemption. Exact updated-head CI and merge remain pending; 55/58 tasks are accepted and three archival tasks remain in progress. Actual ROCm validation on the same application source preserved all 263 ordered words, completed 9 speech chunks and verified MP3, M4B and Audacity exports. The full API report remains 82 passes, zero failures and two prerequisite skips; those two original functions passed separately with a selected source and an owned local LLM. CPU ASR recovered 261/263 words (99.24%) and rejected silence. Native SDK ownership passed 20 tests without skips on each of Linux, Windows and macOS at the accepted publication source. Listening is unverified; no whole-book quality or separate #1090 performance result is claimed.
>
>
> **Current chapter-selection integration.** Integrated accepted chapter-selection fix PR1464 (bb566b76d67d7713277da15e46e7b3020e273aeb). The combined 180 chapter, publication, journal, UI, stage, queue, ECAPA, audio and metadata tests passed in 37.238s without skips. Real copied generated audio exported the exact previewed third chapter with identical cold/cached bytes and absolute offsets (15,530–17,040ms); a forced earlier decoder omission refused selection and preserved prior delivery. CPU ASR recovered all eight selected words. An exact source/AST comparison shows only the two chapter-export methods changed since the actual 22b model run; unchanged generation and full-book export evidence is retained with that explicit source boundary. The fresh 8,688-test release gate and updated PR CI remain pending. No archival task is accepted before merge.
>
>
> **Current spoken-source integration.** Integrated accepted main f752ed83ea1fbb10407eca9dcae79b9898b84490 (PR1465 spoken-source intent). All generation/publication methods except grouping are unchanged from actual 22b model evidence; rerunning grouping on the actual annotated script reproduces exactly the nine generated inputs. The current source real selected export replay preserves cold/cached bytes and offsets, rejects decoder omissions without replacing prior delivery, and CPU ASR recovers all eight selected words. Fresh chapter/spoken regressions and the 8,695-unit release gate qualify changed grouping/export behavior; updated PR CI and merge remain pending. Three archival tasks remain unaccepted until merge.
>
>
> **Qualified current-source archival candidate.** Current chapter-selection-source ./ready.sh passed all eight gates in 878.449s: 8,695 exact inventoried units with zero skips, 72 API passes with zero failures and 12 explicit full-inference exclusions. Validated tree: f756b344fb455f42e85befbb39cf25dc5d86e670. Current spoken/chapter controls passed 68 tests in 11.654s without skips, supplementing the 180 chapter/publication/shared-control cases passed on the preceding bb566b76 source. Real generated audio replay on accepted main f752ed83ea1fbb10407eca9dcae79b9898b84490 preserved selected-file bytes and absolute 15,530–17,040ms offsets across cold/cached exports; a forced earlier decoder omission refused the selection without replacing prior files. CPU ASR recovered all eight selected words. All 38 archival preservation hashes remain exact. Actual ROCm generation/full API/full-book export proof at 22b0de7f is retained for unchanged functions: a source/AST comparison proves the grouping and chapter-export methods changed; actual source regrouped into identical nine generation inputs and selected exports were replayed on f752ed83. The raw full API report remains 82 passes/zero failures/two prerequisite skips; both original skipped functions passed separately with actual source and an owned local LLM (84 distinct API cases across runs). Annotation/review preserved 263 ordered words, nine CustomVoice chunks completed, and MP3/M4B/Audacity artifacts were verified. CPU ASR recovered 261/263 words (99.24%) and rejected silence. Native SDK ownership passed 20 tests with zero skips on each of Linux/Windows/macOS at exact accepted f752ed83 source. Updated PR-head CI and merge remain pending; 55/58 tasks are accepted and three archival tasks remain in progress. Listening is unrun, with no auditory quality verdict, whole-book prosody or separate #1090 performance claim.


## 4. Speed and cost


### Tested and not adopted — a compact wire format for generation (2026-09-02)

*Not a numbered goal: this is a result, and every `### N.N` heading is parsed
as a goal that must sit in the half matching its verdict.*

**Tested and NOT adopted — 2026-09-02.** `generate_script` fails by truncation,
not by malformed syntax, and every entry pays for a JSON wrapper around prose
it must reproduce verbatim. `SPEAKER|INSTRUCT|TEXT` removes that wrapper.
Re-encoding 100,776 real entries across the whole `scripts/` library measured
**25.2% fewer output tokens** — against the shape the model *actually emits*
(all 135 CHUNK responses in `llm_responses.log` are one line with `", "`
separators, never the 2-space form the prompt demonstrates; measuring against
the demonstrated shape would have claimed 32.5% and been wrong).

Run live on the H100: 23 chunks of *The Awakening*, Qwen3.8-27B-UD-Q6_K via
llama-server with `--reasoning off`, both arms sharing a byte-identical RULES
section so only the format spec differs.

| | JSON | LINES | |
|---|---|---|---|
| **22 of 23 chunks** | | | |
| LLM calls | 24 | 23 | −4% |
| completion tokens | 22,287 | **17,859** | **−19.9%** |
| gate rejections | 2 | 1 | |
| **chunk 14 alone** | | | |
| LLM calls | 1 | **26** | |
| completion tokens | 949 | **11,849** | |
| gate rejections | 0 | **25** | |
| **all 23 chunks** | | | |
| completion tokens | 23,236 | 29,708 | **+27.9%** |

**The format works. The tail is what kills it.** On 22 of 23 chunks it does
exactly what the offline count predicted — ~20% fewer tokens at equal or lower
rejection rates. Then one chunk went into a 26-attempt spiral, burning 11,849
tokens (more than half the entire JSON run), taking three adaptive splits and
seven near-miss acceptances, and never passing cleanly — it entered the script
only through the exhaustion-only 0.82 trigram floor, which JSON needed zero
times. A 20% saving became a 28% loss on one chunk in 23.

**What this does NOT say.** Rejections landed on **two distinct chunks in each
arm** — the 26-vs-2 raw counts are an artifact of `process_chunk_adaptively`
reusing the parent chunk number for every split part, and reading them as a
book-wide format penalty would be wrong. Whether the tail is inherent to the
format or a property of that one chunk is untested: n=1 pathological chunk, one
book, one model, and a brand-new lines prompt against a JSON prompt iterated on
for months. That asymmetry alone could explain it.

The code ships behind `--output-format`, defaulting to `json`, so nothing in
production changes.

**ANSWERED ON SIX BOOKS — 2026-09-03. The format saves nothing.**
`lineformat_tail_20260903` ran both arms over six PDNC books. Compared on the
**same 114 chunks per arm**, excluding DaisyMiller (void — its stripped
apostrophes broke BOTH arms, see the apostrophe repair):

| | JSON | LINES | |
|---|---|---|---|
| tokens | 273,687 | 274,096 | **+0.1%** |
| tokens/chunk | 2,401 | 2,404 | |
| tail chunks (>5 calls) | 11 (9.6%) | 14 (12.3%) | |

Per book the spread is enormous and signless — AHandfulOfDust **−38.4%**,
HardTimes −14.8%, AnneOfGreenGables −8.8%, TheInvisibleMan **+40.5%**,
ARoomWithAView **+52.9%**. The 25.2% offline prediction and the −19.9%
single-book non-tail figure both evaporate once retries are counted across
books, and the tail rates are close enough to be indistinguishable at this n.

**Two numbers in the run's own SUMMARY.txt are NOT the answer**, and are kept
here only so nobody re-reads them as one: it reports −19.6% pooled, but that
pools 130 JSON chunks against 118 LINES chunks — different denominators,
because the two arms got different distances into the books that failed. The
row above compares only chunks both arms attempted. The same file's −34.3%
"non-tail" figure has the same defect.

**Closed.** The per-call saving is real and reproducible; it does not survive
contact with the retry loop. Do not re-propose on a token count.

Evidence: `ab_test_runtime/lineformat_ab_20260902/` (single-book comparison),
`ab_test_runtime/lineformat_tail_20260903/` (six-book logs + SUMMARY.txt).

---

## 5. Text handling


### 5.1 Nothing unspeakable reaches the TTS

> **What this is.** Catching characters that have no spoken form before they
> reach the voice engine — things like `■`, `♪`, `∞`, or Chinese/Japanese
> characters embedded in English text.
>
> **Why it matters.** Nobody knows what the engine does with them. It might skip
> them, mangle them, or emit noise. There is currently no check at all, so
> whatever happens, happens silently.
>
> **What the first count found.** Counting the eight source books on 2026-08-06
> gave a partial answer. Chinese or Japanese characters appear inside otherwise
> English text in **five of eight books**, between 23 and 779 times each. And
> one book, local_tag_04, turned out to be **1.4% corrupt** — 6,662 "unknown
> character" marks left behind by a bad text conversion. The app already refuses
> that book at the door, which is correct, and is why it does not appear in the
> three-pass comparison.
>
> **What is still uncounted.** The source files are only the front door. Nobody
> has yet counted what reaches the *voice engine* after all processing, which is
> where the damage would actually occur. That is the measurement still owed.

**Metric** — characters passed to TTS with no spoken form.
**Probe** — source-level count is a script over the input `.txt` files; the
TTS-level count does not exist yet.
**Current** — **measured at the TTS boundary 2026-08-08**
(`tts_boundary_audit.py`, over `normalize_for_speech`'s output for all 48
saved books, 98,134 lines):

| | |
|---|---|
| unspeakable characters in raw script text | 56 |
| removed by normalization | 56 |
| **reaching the TTS engine** | **0** |

**Target — count what reaches the engine, then drive it to 0 with a
verbalization pass. MET, with one exclusion stated below.**

**The zero was not proof the code was sound.** Measured the same day, these
passed through `normalize_for_speech` unchanged: `♪` `∞` `★` `→` `♥` and
`U+FFFD`. Only `■` was handled, and only because it sits in `SPEECH_BREAKS`.
The audit read 0 because the 48 saved books do not happen to contain the
others — local_tag_04's 6,662 U+FFFD are refused by the *source gate* before the
book is ever saved. **The protection was the gate, not the normaliser**, and
anything reaching `scripts/` by another route had none.

`verbalize_symbols` now closes it: named symbols are spoken (`∞` → "infinity",
`→` → "to", `×` → "times"), and anything in an unspeakable Unicode category —
So, Sm, Sk, Co, Cn, Cs, plus U+FFFD — is dropped and **recorded** in the
transformation list rather than removed silently. Currency is deliberately
excluded, since `$` and `£` are speakable. 11 tests in
`test_speech_verbalization.py`.

**The exclusion: pictographic kana are not covered and cannot be, by this
method.** `へ` used as a drawing of a mouth is category Lo — a letter — and
identical to `へ` the particle. Any rule that dropped it would delete Japanese
text. Catching that needs context, not character class, and is not attempted
here.

**Outside evidence that the exclusion is the expensive half.** Liu et al.,
*A First Look at Bugs in LLM Inference Engines* (ACM TOSEM 2025, DOI
10.1145/3788873), hand-coded 929 closed bug reports across llama.cpp, vLLM,
DeepSpeed, MLC-LLM and TensorRT-LLM. Among the bugs whose symptom was bad
output rather than a crash, **character-level faults are the largest single
factor at 36%** — ahead of incoherent semantics (20%), inconsistent output
(17%), length (15%) and repetition (13%). That is a survey of *engines*, not
of this app, and it says nothing about how often pictographic kana appear in a
real book; it is a prior about where output faults cluster, not a measurement
of ours. Taken with the fact that every other factor on their list already has
a gate here, it argues the remaining context-dependent character work is worth
more than it looks, and it is the reason this goal is recorded as MET *with*
an exclusion rather than simply MET.

---

### 5.3 Three-pass vs single-pass generation

> **What this is.** The app contains two different designs for reading a novel:
> the one that ships, and a more elaborate three-stage alternative that nothing
> currently uses.
>
> **Why it matters.** The second one has been carried along — with its own
> settings and instruction files — without anyone ever measuring whether it is
> better. It is either an unrealised improvement or dead weight, and right now
> nobody can say which.
>
> **Why this is reachable, and why either answer is fine.** It needs one fair
> comparison: both designs, same books, same settings, scored against the same
> answer key. Then it gets connected up or deleted. The goal is to *stop not
> knowing*. Carrying an unmeasured alternative forever is the only outcome that
> is not acceptable.

**Metric** — accuracy of `three_pass_generate.py` against the shipped single
pass, paired on line id.
**Probe** — `app/experiments/three_pass_vs_single.py`.

**MET 2026-09-28 — decided by the owner: three-pass is the product, no further comparison.**
The target was "one clean comparison, then wire it in or delete it". It was wired in (below), it
works, and the owner has ruled the single-pass comparison unnecessary: single-pass survives only as
a CLI. Moved to Part II. The history below is kept as the record of how the decision was reached.

**Correction, 2026-09-28: three-pass IS the product, and the "delete" verdict below is withdrawn.**
The app generates scripts with `three_pass_generate.py`: `app/routers/script.py` launches it for
single-book and batch runs alike, and #581 ("Three-pass everywhere", 2026-09-17) made that explicit,
removed the legacy single-pass "Chunk Size" control from the Setup tab (the old `generate_script.py`
CLI still reads it), and gave the three passes their own settings. Development has continued on it
since (#593, #636, #645, #646). The 2026-08-22 "DECIDED: DELETE — do not wire it in" (#404) was
never carried out, and this section went on describing three-pass as "an alternative that nothing
currently uses" after that stopped being true. What remains open is only the measurement: no
clean comparison of **today's** three-pass pipeline against the legacy single pass exists — the
tables below compare August versions of both. Whether that comparison is still worth running,
now that single-pass survives only as a CLI, is the open question.

#### DECIDED: DELETE — do not wire it in. 2026-08-22

Five books, five losses, on both light novels in translation and English
classics. Not one book where three-pass wins, and the spread runs to −28.9:

| book | single | three-pass | delta | corpus |
|---|---|---|---|---|
| pdnc_ahandfulofdust | 57.7% | 28.8% | **−28.9** | PDNC |
| local_tag_04 | 70.9% | 50.6% | −20.3 | light novel |
| local_series_053 | 58.7% | 46.0% | −12.7 | light novel |
| pdnc_themysteriousaffairatstyles | 31.6% | 25.8% | −5.7 | PDNC |
| local_series_0016 | 46.3% | 41.8% | −4.5 | light novel |

`three_pass_vs_single_pdnc.json` and `three_pass_vs_single_mapped.json`. Two
further PDNC books, `thegambler` and `thesignofthefour`, are absent rather
than losing: their three-pass arm failed segmentation and the harness drops a
book missing an arm whole rather than scoring one side against gold.

The goal asked to *stop not knowing*, and either answer was acceptable. The
answer is that the alternative is worse, everywhere it has been measured.

**THE MODULE STAYS, AND THAT IS NOT A HEDGE.** `three_pass_generate.py` is
imported by **55 scripts**, and what they import is its building blocks —
`attribute_batch`, `build_roster`, `get_deterministic_named_entry` — not the
three-pass pipeline. `pdnc_eval.py` scores PDNC with it, `make_fixture.py`
builds fixtures with it, `gold_set_builder.py` builds gold with it. It is the
shared attribution library, which happens to carry the name of a losing
method. Deleting the file would break the tooling that produces our evidence
and make every past artifact unreproducible. What is deleted is the *plan to
wire the three-pass path into generation*, which was the open question.

**What IS orphaned**, and is the real cleanup: seven settings —
`three_pass_segment_temperature`, `three_pass_attribute_temperature`,
`three_pass_instruct_temperature`, `three_pass_segment_output_ratio`,
`three_pass_chunk_size`, `three_pass_presegment_quotes`,
`three_pass_model_profiles` — are declared in `config_settings.py` and exposed
in `app/api_contract/openapi.json` for a path that will now never ship. They are a
production API surface for nothing. Removing them is an API-contract change
that could disturb saved `config.json` files, so it is named here rather than
done quietly.

**Superseded record — ANSWERED 2026-08-09.** Two books, both arms, qwen3-14b:

| book | single | three-pass | delta | comparable lines |
|---|---|---|---|---|
| local_series_0016 | 45.5% | 40.3% | **−5.2** | 134 |
| local_series_053 | 58.0% | 40.6% | **−17.5** | 143 |

**Three-pass loses on both.** Note the shape: three-pass sits at ~40% on both
books while single-pass ranges 45.5 to 58.0, which looks less like a method
that trails and more like one with a ceiling near 40% regardless of the book.

Three-pass is roughly **twice as fast** (40m against 76m on local_series_0016, the one
book where both arms were timed in the same run). For an audiobook, where a
misattributed line is delivered in the wrong character's voice, 5 to 17 points
of accuracy is not worth halving the wall time. **Do not ship three-pass for
accuracy.**

**Getting the second book required a settings change, not a code fix.**
local_series_053's three-pass arm aborted at 38m on one unattributable
one-entry batch, because `three_pass_generate` defaults to
`on_exhaustion='fail'` — correct for surfacing a failure rate, wrong for an
accuracy comparison. Re-run with `fallback` (production behaviour, unresolved
spans become UNKNOWN) it completed all 3929 entries in 63 minutes.

**Scope:** two Japanese light novels in translation. Goal 1.3 established that
this is the project's narrowest evidence base, and nothing here escapes it.

#### REOPENED 2026-08-20: the comparison could not see what the arms do to the text

The accuracy figures above are sound. What they are computed on is narrower
than the verdict drawn from them. `three_pass_vs_single.norm_text` is

```python
re.sub(r"[^0-9a-z]+", "", text.lower())
```

— every quote, underscore, dash and apostrophe deleted before the two arms are
paired. That is the *right* way to match two different segmentations of one
book, and it is why the comparison works at all. But it makes the metric
**structurally blind** to any change in those characters, and three-pass makes
exactly such a change on purpose: on a fully-quoted line it takes `text[1:-1]`
and logs `stripped_dialogue_delimiters`.

Measured over the very artifacts this verdict was computed from
(`script_text_fidelity.json`), it does not strip *some* quotes. It strips all:

| book | source quoted spans | single-pass kept | three-pass kept |
|---|---|---|---|
| local_tag_04 | 1245 | 460 — **37.0%** | 0 — **0%** |
| local_series_0016 | 1074 | 657 — **61.2%** | 0 — **0%** |
| local_series_053 | 2224 | 1033 — **46.5%** | 0 — **0%** |

**2,150 entries differ between the arms in a way the comparison could not
report.**

#### CORRECTION: the quote-dropping is deliberate, and the real defect was fixed 2026-08-18

Written before reading `1f6be7a`, which says it plainly: generation is *told*
to drop the outermost quotes, because `text` is what the TTS voice says. That
is right for the audio. The defect was never the missing punctuation — it was
that **the fact of a line being speech was thrown away rather than moved**, and
that compliance varied so widely (22%, 16%, 1% across three books) that
downstream code could rely on the marks being neither present nor absent.

`dialogue_spans.py` fixed it: the spoken text is mapped from the **source**,
before any model runs, and each entry carries `spoken` and `source_span`.
`spoken` absent means the line could not be located — a different claim from
`spoken: false`.

The commit also records, in advance, the trap this section fell into: *"a book
whose source carries 6,925 quote marks came to be recorded here as one that
does not mark dialogue with quotes: I was reading our own lossy output and
calling it the author's convention."* The retention figures below are from
artifacts generated on 2026-08-09 and 2026-07-19 — **both predate the fix** —
so they measure the old behaviour, not the current pipeline.

They are kept because they still establish the one thing the accuracy metric
could not see, and because the asymmetry they expose is real and was not fixed
until today: single-pass carried the map, **three-pass never did**.

#### The pre-fix numbers, and what they were mistaken for

Measured against the SOURCE rather than against the other arm, single-pass is
not a clean baseline that three-pass departs from. It discards 39–63% of the
book's quoted spans by itself. And on a production title outside this
comparison — `collect_7`, generated by the shipped single-pass path —
retention collapses:

| | |
|---|---|
| quoted spans in the source | **3,434** |
| entries carrying a quote in the generated script | **67** |
| **retention** | **2.0%** |

Read correctly, that spread — 61% to 2% on the same instruction — is not a
scandal about lost punctuation. It is the evidence that **punctuation was never
a usable signal for whether a line is speech**, in either arm, which is exactly
why the map was built. The 2.0% book is not a broken audiobook; it is a book
whose script could no longer answer "which lines are dialogue" until
`source_span` carried the answer beside it.

**One caveat on the metric, and it is the user's.** Quote marks are one
convention among several — dialogue can be marked with dashes, with nothing at
all, or by layout, and a book using another convention would score 0% here
while losing nothing. That is why retention is measured against **each book's
own source**: `collect_7` uses quote marks 3,434 times, so for that book
the measure is sound. It should not be applied to a book without first checking
that the book quotes at all.

**Whether that matters was also assumed, so it was measured at the speech
boundary** — `normalize_for_speech` is what the engine actually receives:

- **`"` survives to the engine.** It is not in `SPEECH_BREAKS`. So single-pass
  sends quote characters to TTS and three-pass sends none: a difference in what
  gets synthesised, not only in what is readable on the page.
- **`_` is removed and replaced by a sentence break.** `He said _hello_
  softly.` reaches the engine as `He said. hello. softly.` — three sentences
  where the author wrote one. This happens for **both** arms, so it is not a
  difference between them; it is a separate finding about emphasis markup
  becoming prosody. It is also rare in this corpus: one entry in three books.
- **`-` survives unchanged**, and is neither a differentiator nor altered.

**What this changes about the target.** "Wire it in or delete it" was to be
decided on accuracy alone. Accuracy still favours single-pass by 5.2 and 17.5
points and nothing here softens that. But the deletion case is now *stronger
and better founded* than the goal recorded — three-pass also destroys the
dialogue delimiters that reach the voice engine — while the comparison that
produced the verdict remains unable to say so on its own. The blindness is
pinned by `test_script_text_fidelity.py` rather than fixed, because fixing it
would break the pairing; the tests exist so the next reader of 5.3 finds a
statement of what it does not measure.

#### THE NEW TEST RAN, AND IT SPLITS 2-1 — 2026-08-20

**No GPU was needed after all.** The map is derived from the SOURCE, so it can
be applied to scripts generated before it existed: `retrofit_dialogue_map.py`
locates each entry's text in its own source and marks it. On the worst case in
the library — `collect_7`, the 2%-retention book — it still locates 89.4%
of entries. The 5.3 pair retrofits at 84.1–95.7% (single) and 70.3–88.2%
(three-pass).

**Of the lines the source confirms are dialogue, and that BOTH arms located,
how many did each arm attribute to a character at all?**

| book | paired lines | single | three-pass | McNemar |
|---|---|---|---|---|
| local_tag_04 | 760 | **84.5%** | 75.7% | 1.8e-06 |
| local_series_0016 | 917 | 58.9% | **84.5%** | 5.5e-50 |
| local_series_053 | 1663 | **86.5%** | 77.1% | 7.2e-13 |

**Single-pass wins two, three-pass wins one — and it wins it on the book where
single-pass is worst** (58.9%, its only sub-80 figure). Every result is
overwhelmingly significant, so this is not noise; the arms fail *differently*,
and which is better depends on the book. That matches [[style_routing_per_book]]:
methods here split hard by writing style.

**This nearly went out wrong, twice.** The first version of the comparison
scored agreement about `spoken` and got 100% on every book — a tautology, since
both arms read that fact from the same source. The second counted `UNKNOWN` as
an attribution because it is not `NARRATOR`, which put three-pass ahead by
10–37 points on all three books; three-pass alone carries 118 UNKNOWN lines on
local_series_0016. Counting an explicit "I cannot tell" as a success reversed two of
three results. Both traps are now pinned by tests.

**What it does NOT say.** This metric asks whether the arm named *anyone*, not
whether it named the right person — a wrong name counts as attributed. That is
the old 5.3 metric's question, and both are needed: single-pass is better at
*who*, three-pass is better at *not giving up*. For an audiobook the two
failures sound different — dialogue read in the narrator's voice against
dialogue read in the wrong character's voice — and which is worse is 7.1's
question, not this one's.

**The target should no longer read "wire it in or delete it."** Neither arm
dominates. The open question is whether the choice is per-book, and 5.3's
two-book sample cannot answer that.

#### THE WHOLE LIBRARY IS NOW MEASURABLE — 29 books, not 1

The map is derived from the source, so it retrofits: `retrofit_dialogue_map.py`
matched all **29 saved books** to their source texts by content (filenames do
not map, and no manifest records the pairing) and located **89.4–96.5%** of
entries in each. Nothing was regenerated and `scripts/` was not modified.

Asked which source to trust, the two candidates were measured rather than
argued. Extracting `local_epub_009` through the app's own
`extract_epub_text` against the plain-text copy: 0.414 M chars against 0.418 M,
**89.3% of script lines located against 89.7%**, same convention detected. The
text extractions are faithful; either source serves.

**A third instance of the same bug had to be fixed first.**
`measure_dialogue_attribution.measurable()` refuses a book whose entries carry
too few quotation marks — correct when punctuation was the only way to see
dialogue, and paid for by the detector that found 22 spoken lines in a
6,173-entry book. But `classify()` already prefers the recorded `spoken` fact,
and the gate ran ahead of it and never consulted it. It refused **28 of 29
retrofitted books**, each reported as "does not mark dialogue with quotes"
while carrying a map built from a source that quotes 3,434 times. A guard built
for the guess, still blocking after the guess had been replaced.

**With that fixed, the shipped pipeline measures well:**

| | |
|---|---|
| books measured | **29 of 29** (was 1) |
| spoken lines | 36,705 |
| left attributed to NARRATOR | 951 |
| **rate** | **2.6%** (range 0.5–6.6% per book) |

This goal previously rested on one book. It now rests on the whole library, on
source-derived truth rather than punctuation, and the answer is that dialogue
is misfiled as narration about once in forty lines.

#### THE EXPANDED TEST, QUEUED 2026-08-20

The retrofitted answer above is on scripts generated 2026-08-09, which predate
a fortnight of changes to both generators — near-miss repair, narrator hints,
source speaker labels, the map itself. So it describes a pipeline that no
longer exists, and it rests entirely on **four Japanese light novels from one
person's library**, which is [[Rule 1.3]]'s standing complaint about this whole
project's evidence base.

`run_chains/dialogue_map_5_3_20260826.sh` re-runs both arms fresh on seven
books: the three light novels, plus **four PDNC novels** — public domain, with
quotation annotations published by other researchers, so the result is on
record and checkable by someone who is not us. PDNC also carries **gold speaker
labels**, which lets both axes be measured on one run: did the arm name anyone,
and was that anyone right.

**The four were chosen by PDNC's own quote types, not by feel.** Explicit
quotations name the speaker beside the line and are the easy case:

| novel | Explicit | Anaphoric | Implicit | quotes | characters |
|---|---|---|---|---|---|
| TheGambler | 12% | 50% | 39% | 767 | 27 |
| TheSignOfTheFour | 13% | 36% | 51% | 640 | 35 |
| TheMysteriousAffairAtStyles | 13% | 19% | 68% | 1861 | 30 |
| AHandfulOfDust | 18% | 9% | **74%** | 2337 | **104** |

`AHandfulOfDust` is the extreme on both axes at once — three quarters of its
dialogue names nobody, across a cast of 104. `AlicesAdventuresInWonderland`, at
82% Explicit, is deliberately excluded: it would flatter both arms.

Cost, scaled from local_series_0016's measured 75.5 min single / 39.7 min three-pass at
0.29 MB: roughly **12–14 hours**. The public books run first, so a chain that
dies overnight has still produced the evidence that is not already here.

#### THE TEST AS ORIGINALLY QUEUED, 2026-08-20

The map makes 5.3 answerable on something the old key could not delete.
`dialogue_map_compare.py` compares the arms on `spoken`/`source_span` rather
than on punctuation: how many of each arm's entries can still be located in the
source, whether the source calls them speech, and — on the lines **both** arms
located — whether they agree, with McNemar over the disagreements.

**Three-pass was wired to the same map to make that fair.** It had never
carried one. Comparing before that would have measured which arm received a
patch, not which design is better — the same confound, one level up, that this
whole section is about.

Nothing can be scored yet: every script on disk predates the map, and the
comparator **refuses** such a pair rather than reporting 0% located as an arm
failure. `run_chains/dialogue_map_5_3_20260826.sh` re-runs both arms on
local_series_0016 and local_series_053 through the existing harness — one definition of
how to run an arm, not a second — and then scores accuracy, dialogue map and
text fidelity **on that one run**, so the axes cannot be attributed to
different generations. Roughly four hours.

What would move the verdict: 5.3 says delete three-pass on a 5.2–17.5 point
accuracy deficit. If it locates its lines as well as single-pass does, that
deficit is the whole case and it still loses. If it locates markedly fewer, the
case is stronger than recorded. If it locates **more**, that is the first
evidence in its favour and this goal should say so.

**Still not measured:** whether a listener can hear the difference between a
quote reaching the engine and not. That is 7.1's question and needs ears.

**Target — one clean comparison, then wire it in or delete it.**

---

#### Being re-answered on fresh scripts, and the interim disagrees

The 2026-08-09 answer was taken on scripts generated 2026-08-09, before a
fortnight of changes to both generators. A fresh run is in flight
(`dialogue_map_5_3_20260826.sh`). Two of three light novels have both arms:

| book | single | three-pass | delta | comparable |
|---|---|---|---|---|
| local_tag_04 | **70.9%** | 50.6% | −20.3 | 79 |
| local_series_0016 | **46.3%** | 41.8% | −4.5 | 134 |

Single-pass leads on both, and **local_series_0016 reverses** the recorded result,
which had three-pass much better there. Neither three-pass run failed: both
report `status: complete` with zero diagnostic failures and no exhaustion
fallbacks, so this is not a degraded arm. Three-pass was also the FASTER arm —
54 min against 113 on local_tag_04, 38 against 68 on local_series_0016.

local_series_053 is missing: the stage was killed by its own 6h cap at chunk 86
of 110 and produced neither arm, so the scoring step never ran and the run
wrote no combined artifact at all — which is why the table above is assembled
from the per-book files rather than cited. Re-queued after #381 made the
finished three-pass arms reusable. **The four PDNC books are the half that
makes this checkable by someone else, and they are running now.**

Treat the table above as interim: two books, 213 comparable lines, and
[[ab_underpowered_single_pass]] applies.

### 5.5 Foreign words are said as foreign words

> **What this is.** Ordinary Japanese and Chinese words that appear inside
> English prose — not character names, which 5.2 already covers. A translated
> light novel keeps the words the translator chose to leave untranslated.
>
> **Why it matters.** These are not mispronounced occasionally, they are
> mispronounced *every time, identically*, which is why 5.2's consistency
> metric cannot see them. Measured 2026-08-16 by rendering each in a carrier
> sentence and transcribing with an English and a Japanese ASR:
>
>     arigatou   heard as "Ara got to"   parsed as three English words
>     kawaii     heard as "Kauai"        the Hawaiian island
>     senpai     heard correctly         needs no entry at all
>
> **Why this is reachable.** The mechanism already exists and ships empty by
> design (5.2's `pronunciation.py`). What was missing was knowing *which*
> words need an entry, and that is now measured rather than guessed.

**Metric** — `recovers_word`: the term's kana reading appears **unbroken and
in order** in the transcript, compared on readings so 人間 and ニンゲン count as
the same word. Not WER: a respelling that works makes the ASR hear Japanese,
which WER punishes.

> **This definition is the goal's second one, and the first was wrong.** Until
> 2026-08-17 the score asked whether each kana appeared *anywhere*, in any
> order, so タナカ scored a perfect 1.0 against a transcript holding タ, ナ and
> カ in three unrelated words. Of 768 terms scoring 1.0, **only 51% contained
> the word**; the rest were the mispronunciations this goal exists to catch
> (`フタバ` → フォータバー, `セイイチ` → セイチー) scored as successes. The
> generation was checked before the scoring was blamed: 12 of 12 stored WAVs
> re-transcribe byte-identically, 0 of 12 plain/respelled pairs are the same
> audio, 0 render errors across 5,880 terms. The audio was always fine; the
> question asked of it was not. See Rule 21 and
> `app/experiments/rescore_respellings.py`.

**Probe** — `app/experiments/measure_respellings.py`, over candidates found by
`discover_foreign_terms.py` and `lexicon_corpus_scan.py`. Finished runs are
re-scored without regenerating audio by `rescore_respellings.py`.
**Current** — 9,381 candidates scanned from 6,501 EPUBs; **6,060 measured and
re-scored**. On the shipped books: 82 terms present, every one in a measured
state — 10 entries, 60 recorded unfixable, 12 the plain form already says.
**MET on the target as written, 2026-09-13**; see the last entry for what
that does and does not cover.

**Evidence** — `respelling_measure_rescored.json` (7,775 terms, the -eh
baseline every arm below is paired against) and `respelling_e_row__ay_n1600.json`
(1,419 terms, the whole pool containing an -eh mora). The three /e/-row arms
are `respelling_e_row__e.json`, `respelling_e_row__ei.json` and
`respelling_e_row__ay.json`; `respelling_e_row__ay_n1200.json` is **partial**
(1,129 of 1,200 terms) and is labelled so in the structural audit — it is
superseded by the n1600 run and should not be quoted.

**A LISTENER OVERTURNED THE ROW CHANGE THE SAME DAY, and the metric with it.**
Eight terms, three takes each, positions rotated, key hidden until each answer
was saved (`respelling_earcheck.json`). On the four terms that justified the
change — the ones where ASR heard the whole word in `-ay` and not in `-eh` —
the listener chose the `-ay` take **0 times**, and chose the *un-respelled*
take 3 of 4. Across all eight: no respelling 4, `-eh` 1, `-ay` 1, "none
sounded right" 2. The listener's choice matched the recogniser's in **2 of 8**.
`respell()` is back to `-eh`; `-ay` is not disproven, it is unsupported by the
only instrument that measures what this goal claims.

**Six of the eight notes named the same thing unprompted — pauses.** "Weird
pauses", "sounded robotic", "the biggest problem is the pausing". That is a
mechanism, and it measures: over 400 terms, respelled clips pause internally
where plain ones do not — **341 of 384 discordant terms, sign test p=1.1e-58**
(`respelling_pauses.json`) — and the two vowel rows are indistinguishable
(p=0.10). So the pause belongs to the *form* of a respelling, not its vowels.

**Why that would fool the metric.** `recovers_word` asks whether the reading
appears unbroken and in order in the transcript. A voice that says the pieces
cleanly, with gaps between them, satisfies that exactly — while a listener
hears a chopped non-word. The metric and the ear then diverge systematically,
which is what happened. **The hyphen is the suspect** (`seh-n-seh-ee`), and
`--separator none|space|dot` arms are queued to test it, with a second
listening test to follow. Until that lands, no respelling figure in this goal
should be read as a claim about how anything sounds.

**The /e/ row was measured and changed, 2026-08-18 — and reverted.** Paired on identical
terms against the shipped `-eh`, with the plain (no respelling) arm as an
explicit noise floor:

    arm    recovery   vs -eh    McNemar p    plain control p
    -ay      14.0%     2x        2.5e-11        0.77
    -ei      10.5%     -         0.25           0.51
    -e        2.0%     0.25x     1.9e-4         0.39

`-ay` held at 391, 780 and 1,419 terms as the sample grew and the control is
null at every size, so this is not the TTS→ASR drift that flips 34 verdicts in
391 on identical input. `respell()` now defaults to `-ay`; `-eh` stays
selectable so the comparison remains reproducible. **This changes no audio
today**: `pronunciation.json` ships 42 names with empty respellings and nothing
in the app calls `respell()` — the table feeds the measurement, not the
product.

**The result that matters is not a list of respellings, it is when to use
one** — and the honest answer is *rarely*:

| | terms | outcome |
|---|---|---|
| plain spelling already said it right | 967 | respelling **breaks 72%** of them |
| plain spelling got it wrong | 5,093 | respelling **rescues 13%** of them |
| net across all 6,060 | | **687 recovered against 701 lost** |

**Respelling is roughly break-even, and actively harmful applied broadly.** The
entry rule stands and is now the stronger claim: respell only where the plain
form demonstrably fails, and even there expect it to work about one time in
eight. Rule B (vowel absorption) is worse — 7 recoveries in 268 terms.

The useful output is the near-miss list: terms where the phonemes moved the
right way and one specific thing is still wrong — `カワラマチ` → こわらマチ,
`サカキバラ` → さっかきばら, `ウチガタナ` → うちがたんな. Those are fixable by a
hand-written entry in a way that "the model has no idea" is not.

**BOTH HALVES NOW EXIST, over the measured corpus (2026-08-20,
`lexicon_candidates.json`, built by `lexicon_from_measurements.py` from
artifacts already on disk - no GPU, no regeneration).** Of 7,607 measured terms:

| | |
|---|---|
| the plain reading already says the word | 933 — *an entry here would do harm* |
| measured to help → **entry** | **1,056** |
| recorded as one respelling could not fix | **5,618** |

Every term the plain reading fails is now in one of the two required states.
The 933 are excluded on measurement, not taste: respelling breaks **69.7%** of
the words the engine already said correctly.

**How far to trust the 1,056 is a separate question, and the answer is "less
than it looks".** Restricted to terms that more than one arm actually measured,
a rescue reproduced only **101 of 380 times (26.6%)**. Some of that gap is a
real separator effect - the hyphen rescues 15.2% against the no-separator
form's 10.2% - and the rest is the pipeline's own churn, which is not small: 34
of 391 verdicts flipped on IDENTICAL input in the plain control. Each entry
therefore records `arms_measuring`, `arms_rescuing` and `corroborated`, and
**101** of the 1,056 are corroborated by more than one arm while **676** were
measured only once and cannot be corroborated either way.

**So the lexicon is not written from this file automatically.** Shipping 1,056
entries built on single readings would be the 38%-versus-13% mistake wearing a
different hat. `--write-lexicon` exists and is off by default.

**Target — every term in the shipped books whose plain form does not produce
the word either has a measured entry or is recorded as one respelling could
not fix.**

**THE SCAN HAS NOW BEEN RUN — 2026-09-04, and the goal stays open at 78.0%.**
`shipped_book_lexicon_coverage.py` discovers the foreign terms in the 29 saved
scripts using `discover_foreign_terms`' own detector and roster filter -
imported, not reimplemented - and asks of each which state it is in:

| | terms |
|---|---|
| foreign terms in the shipped books | **82** |
| has a measured entry | 9 |
| recorded as one respelling could not fix | 55 |
| **in NEITHER state** | **18** |

**Coverage over the shipped books is 78.0%, not the 87.7% this goal records
over the measured corpus**, and the two are different populations: 6,674 terms
were measured, of which only 82 occur in a book we ship. The eighteen are
`barusu, basuru, daichi, deka, gauaa, gaurururu, kuchibashi, makoto, manga,
mano, maringo, masaharu, masahiro, meimei, nezumi, pachinko, subara, tsundere`.
Several read as names the roster filter did not catch, which is worth checking
before any of them is measured — a name has its own discovery path.

**THE EIGHTEEN TRIAGED — 2026-09-04, and only FIVE are this goal's kind of
word.** All eighteen occur only in the local_title_001 scripts. Classified from the
context sentence, the SudachiDict reading, and a web lookup for the cases the
offline tools got wrong:

| class | terms | n |
|---|---|---|
| **loanword — in scope** | `manga`, `pachinko`, `deka`, `kuchibashi`, `meimei` | **5** |
| name — character | `baru`, `barusu`, `basuru`, `subara` | 4 |
| name — real person | `daichi`, `makoto`, `masaharu`, `masahiro`, `nezumi` | 5 |
| name — place | `maringo` | 1 |
| not Japanese | `mano` | 1 |
| onomatopoeia | `gauaa`, `gaurururu` | 2 |

**The names are not roster failures.** `barusu` is Ram's nickname for Subaru
with the *su* moved to the end; the rest are afterword credits. None of them
SPEAKS, so no roster would ever have held them — they are mentioned, not
labelled, and belong to the name path rather than to a loanword lexicon.

**THE OFFLINE TOOLS WERE WRONG ABOUT TWO, both in the direction that would have
put the wrong word in the lexicon.** SudachiDict returns `nezumi` as the common
noun ネズミ, "rat" — it is the author's pen name, Nezumi-iro Neko 鼠色猫. And it
tags `mano` a proper noun; the line reads "mano a mano", which is Spanish, and
it was flagged only because it is absent from an ENGLISH dictionary. A
dictionary lookup of a romanised string cannot tell which sense is on the page.

**So MET requires five terms, not eighteen** — and the other thirteen recorded
as out of scope, which this triage does. Measuring them would put an author's
credits and a Spanish idiom into a Japanese-loanword lexicon.

Evidence: `ab_test_runtime/experiments/shipped_term_triage.json`.

**THE EIGHTEEN WERE TRIAGED, THEN THE IN-SCOPE FIVE WERE MEASURED — 2026-09-04.
Coverage moves 78.0% -> 81.7%, and the more useful result is that the question
was mis-framed.** Thirteen of the eighteen are not foreign loanwords at all:
nine are names (`masaharu`, `masahiro`, `makoto`, `nezumi`, `subara`, `barusu`,
`basuru`, `maringo`, `daichi` - among them a character nickname, afterword
credits and an author's pen name), one is a place, `mano` is Spanish, and
`gauaa`/`gaurururu` are growls. **That triage is a judgement, not a
measurement** - made from the surrounding sentences, a dictionary and a web
search, and recorded here so it can be disputed. It matters that it was made:
measuring all eighteen would have written a pen name and a Spanish idiom into a
Japanese-loanword lexicon, which is the failure this goal exists to prevent.

The five in scope were measured on the local card
(`respelling_five_terms_ja.json`, `respelling_five_terms_unattributed.json`;
two passes, because `--verdict` is an exact match and `meimei` is attributed
`unattributed`, and because `--min-books 20` would silently have dropped `deka`
at 6 books and `kuchibashi` at 4):

| term | books | plain says it | respelled | outcome |
|---|---|---|---|---|
| kuchibashi | 4 | no (0.25) | クチバシ, clean | **entry** |
| manga | 3602 | **yes** (1.0) | マネガブ | **harm** |
| pachinko | 111 | **yes** (1.0) | シーナコー | **harm** |
| deka | 6 | no | no | no change |
| meimei | 58 | no | no | no change |

**One entry from five terms, and two of the five were made worse** - the two
the engine already pronounced correctly. That is this goal's 69.7% harm rate
reproduced on the terms that actually ship, and it is the entry rule earning
its keep rather than a new finding.

**Three of the five never needed measuring, and the scan should have said so.**
`manga`, `pachinko` and `deka` were already in
`respelling_measure_rescored.json`. They counted as `NEITHER` because
`shipped_book_lexicon_coverage.py` defines that state as *absent from the entry
list and absent from the unfixable list* - and a term whose plain form already
works is absent from both by design, since an entry would do it harm. **The
scan reports a correctly-handled term as uncovered.** Nine of the fifteen still
listed are in exactly that state. The 81.7% is therefore a floor, and the
instrument, not the lexicon, is what needs the next fix (goal 6.6).

**`deka` disagrees with itself across arms** - `plain_recovers_word` is `True`
in the rescored baseline and `False` in today's run, same word, same plain
spelling, no respelling involved. That is the 34-in-391 churn this goal already
records, landing on one term in five. Its new verdict is not load-bearing and
no entry rests on it.

Rebuilt `lexicon_candidates.json` over the three arms it already named in
`arms_read` plus the two new ones: 1,057 entries, 5,620 recorded unfixable, 931
excluded because the plain reading already works.

**Two of the fifteen that remain are unexplained**: `tsundere` left the list
and `baru` joined it, and neither term was measured today. Until that is traced
the fifteen should be read as approximately, not exactly, the remainder.

**THE SCAN WAS THE PROBLEM, AND IT IS FIXED — coverage 81.7% -> 95.1%,
2026-09-04.** Goal 5.5 reaches its conclusions in THREE states, and the scan
knew two. `lexicon_candidates.json` stored the third — the engine already says
the word, so an entry would do harm — as a bare count, so the consumer had no
way to recognise a term in it and filed each one under `NEITHER`. Eleven of
the fifteen were in that state:

| | before | after |
|---|---:|---:|
| with a measured entry | 10 | 10 |
| recorded as one respelling could not fix | 57 | 57 |
| plain reading already says it | *not representable* | **11** |
| in neither state | 15 | **4** |
| coverage | 81.7% | **95.1%** |

Nothing was measured to earn those 13.4 points. The terms were already
finished; the instrument could not say so. `plain_already_works` is now written
as a list beside its count, and a candidates file predating the key returns an
empty set and prints a note rather than silently reporting the old number —
a scan whose answer depends on which version wrote its input is worse than one
that refuses.

**A second instance of the same defect turned up while testing this one.** Run
from a worktree, where `scripts/` is not checked out, the scan printed `0 books
scanned, coverage None` and exited 0. It now refuses. Both bugs have the shape
6.6 names: a check reporting success or a gap where it has simply not looked.

**The four that remain are the ones triage said not to measure** — `basuru` and
`subara` (name fragments), `gauaa` and `gaurururu` (growls). The scan now reads
`shipped_term_triage.json` and reports that judgement **beside** the coverage
figure, never inside it: knowing a term is a growl stops it being re-triaged,
but it was decided by reading sentences and looking words up, not by measuring,
and folding it into `coverage_percent` would let a judgement close a
measurement goal. Zero of the four are unexplained.

**5.5 stayed open at this point.** Four terms in the shipped books had no
measurement, and the target asks for measurement. The remaining work was
smaller than it had ever been, and honestly sized rather than inflated by an
instrument that could not see its own third answer.

**THE FOUR WERE MEASURED — 2026-09-13, and the target is met.** They were
never in `lexicon_attributed.json` at all: the corpus scan's book threshold
dropped them, so no flag of `measure_respellings.py` could reach them.
`--terms` now builds a row for a named term by the same romkan rule the
detector uses, with the book count from the coverage scan, and refuses a
term that does not romanise. One carrier sentence each, plain and respelled,
whisper.cpp `ggml-base` in Japanese, scored on readings
(`respelling_measure_shipped_neither_20260913.json`):

| term | triage | plain heard | respelled heard | state |
|---|---|---|---|---|
| basuru | name fragment | バスル | バスルー | **plain already works** |
| subara | name fragment | スーパー | スーパーラー | could not fix |
| gauaa | growl | an unrelated sentence | an unrelated sentence | could not fix |
| gaurururu | growl | ガワー・ロー・ルー | グロー! ×5 | could not fix |

Respelling helped none and hurt none. Fed in as a sixth arm of
`lexicon_from_measurements.py`, the coverage scan reads **82 of 82 shipped
terms in a known state: 10 entries, 60 unfixable, 12 plain-already-works,
NEITHER 0 (100.0%)** (`shipped_book_lexicon_coverage.json`). That is the
target sentence satisfied literally: every term whose plain form fails has
an entry or a could-not-fix record.

What it does not cover, kept next to the number: the measurement is one
carrier sentence per term through one ASR model; "could not fix" means one
respelling rule failed once, not that no spelling could ever work; the two
growls are onomatopoeia the triage already judged out of scope for a lexicon,
and recording them as unfixable is bookkeeping, not a finding; and an entry
is "confirmed by ear" only through 7.1, which this goal has never claimed to
replace. The goal is met on what it measures.

**A note on how this was nearly got wrong.** The first version parsed the
discovery script's stdout with awk and returned three terms that were words
from the report's own prose — `candidate`, `only;`, `scripts,` — and missed two
real ones. Importing the detector changed the answer from 80/17 to 82/18. The
scan is cheap; parsing a human-readable report is not the cheap way to do it. Both halves matter, and the second is now the larger: **87% of that
band was not rescued** by either derivation rule, so most of this goal's
output will be recorded failures rather than entries. A word a respelling
cannot help needs saying so, rather than leaving a blank that reads as an
oversight.

**Not settled by the ASR.** Kana agreement shows the phonemes moved; it does
not show the result sounds natural in an English sentence. Entries are
proposed by measurement and confirmed by ear — see 7.1.

---

### 5.6 The training corpus says what the books say

**MET on 2026-09-04.** The corpus is repaired, and the repair was measured
rather than assumed. It buys nothing, which is the useful half of the result.

**The defect, never in dispute.** 10 of PDNC's 28 novels lost every apostrophe
upstream, putting 1,796 broken contractions - `dont`, `Im`, `wont` - into 728
of the 3,974 training rows. **18.3% of the corpus** taught the model that
English contractions contain a space or nothing at all, and every adapter this
project has trained learned from that text, all seven arms of the 14B ladder
included. Fixed by `apostrophe_repair.restore_stripped_apostrophes`, wired into
`get_preprocessed_source`, with `ladder_mixture_20260901_repaired.jsonl` built
beside the original: 1,796 breaks to 0.

**FIRST ATTEMPT, Qwen3.5-9B, could not answer.** Both arms landed BELOW base
(damaged -2.3, repaired -5.7 against a 64.8% base), so there was no positive
effect for the defect to eat into. A test whose instrument has no signal cannot
report the absence of one ([[Rule 21]]).

**THE DECIDING RUN, Qwen3-14B, matched to the shipped `lr2e5_r16` arm.** Two
adapters, mixtures differing in 1,796 characters and nothing else - same rows,
same order, same seed, same hyperparameters - scored on local_tag_04:

| arm | tuned | vs base |
|---|---|---|
| base (identical in both) | 54/88 · 61.4% | — |
| damaged corpus | 62/88 · 70.5% | **+9.1** |
| repaired corpus | 59/88 · 67.0% | **+5.7** |

The instrument worked this time: +9.1 reproduces the shipped arm exactly, so a
benefit was detectable had one existed.

**The 3.4-point gap is NOT a penalty, and the paired test is why.** The two
arms score the same 88 lines, so the totals are the wrong comparison:

| | count |
|---|---|
| both arms correct | 58 |
| damaged only | 4 |
| repaired only | 1 |
| neither | 25 |

**Five discordant lines, split 4–1, exact McNemar two-sided p = 0.375.** 83 of
88 lines are identical between the two adapters - which is what a 1,796-character
change in a multi-megabyte corpus should look like. Anyone citing "repair costs
3.4 points" is reading a coin flip.

**WHAT THIS RETIRES.** "Retrain everything on clean data" is no longer a
standing obligation. Every adapter here learned from the damaged text and it is
not costing measurable accuracy.

**WHAT IT DOES NOT SAY.** Repairing the INPUTS was justified independently and
stays - `generate_script` was failing outright on DaisyMiller because of it.
This measures the TRAINING corpus only. And it is one book, 88 lines, one seed
per arm: enough to reject "repair is worth points", not enough to prove exact
neutrality. The 9B run showed the same direction on 3 discordant lines; two
non-significant results agreeing on a sign is noise, not a pattern.

Evidence: `ab_test_runtime/experiments/distill_eval__qwen3-14b-apos-damaged-h100-20260903.json`,
`ab_test_runtime/experiments/distill_eval__qwen3-14b-apos-repaired-h100-20260903.json`,
`ab_test_runtime/experiments/distill_eval__qwen35-9b-apos-damaged-a6000-20260904.json`,
`ab_test_runtime/experiments/distill_eval__qwen35-9b-apos-repaired-a6000-20260904.json`,
`app/apostrophe_repair.py`, `app/tests/test_apostrophe_repair.py`.

---

## 6. Measurement integrity


### 6.1 A ceiling must bound its arms

> **In short.** If the "best possible score" comes out lower than a score
> something actually achieved, the test is broken and must say so out loud
> instead of printing a tidy table. This is now automatic.

Covered at 2.2. Enforced by `find_invalid_anchors`, reported in every score
artifact as `anchor_invalid`.

**Target — 0 comparisons published from an eval set with an invalid anchor.
MET 2026-08-08**, now asserted rather than observed.

`test_score_anchor.py` pins the *detector* against constructed inputs.
`test_published_anchors.py` pins the *artifacts*: it walks every
`*_score.json` in the evidence tree and asserts each records
`anchor_invalid`, that it is empty, and — re-derived from the summary rather
than trusting the recorded flag — that every arm scores below its ceiling. A
correct detector nobody reads is exactly the 2026-08-06 failure, so the goal
needed a check over real files, not fixtures.

---

### 6.2 One source per decision

> **In short.** Any setting written down in more than one place will eventually
> disagree with itself, and the disagreement will be silent. The training-speed
> dial was written in four places; three said one thing, one said another — and
> the button in the interface used one of the wrong ones. That is how the
> babbling voices in 2.3 reached users' hands.
>
> **Why this is reachable.** Each case is small and permanent once fixed: write
> the value once, have everything else refer to it, and add a test that fails if
> a copy reappears. Two done, one known outstanding.

**Metric** — settings defined in more than one place.
**Current** — three found and fixed: the training learning rate,
`is_remote_llm`, and `config["llm"]` versus `config["llm_local"]` — the last
of which cost an hour on 2026-08-06 when a run dialled a dead endpoint while a
working server sat idle. **MET 2026-08-16**
(`app/tests/test_llm_config_source.py`, 8 tests).

`config["llm"]` is a mirror of the active profile, not a source: `/api/config`
copies the profile named by `llm_mode` into it and refuses to save a
disagreement, but anything writing config.json outside that endpoint updates
one and not the other. The rule for resolving the active profile had been
written out by hand in two different spellings, each with a comment citing
Rule 15. It now lives in `lmstudio_settings.get_active_llm_config`, with the
two former spellings kept in the test as the reference behaviour the single
implementation must reproduce.

Two experiment probes were also reading `llm_local` directly, so they ignored
the toggle while reproducing a pipeline that honours it.
`benchmark_runner._get_llm_benchmark_target` is deliberately exempt and the
test records why: it resolves an explicitly named endpoint so both can be
measured independently of the toggle, which is a different question.

**Target — 0 known parallel definitions; each new one gets a test that asserts
the copies agree.** The guard is
`SingleImplementationTests.test_the_active_profile_rule_lives_in_one_place`,
which fails on a re-introduced copy anywhere under `app/`.

---

### 6.3 Indexes describe committed state

> **In short.** The record of results must be reproducible by someone else on a
> fresh copy. One index was quietly built partly from files that only existed on
> this machine, so it looked perfect here and was permanently wrong everywhere
> else.

**Metric** — index checks passing on a clean checkout.
**Current** — **MET**, after `collect_results.py` was found scoring gitignored
files and stamping rows with file mtimes.

**Target — every index check passes from a fresh clone with no untracked
files.**

---

### 6.4 No skipped tests

> **In short.** A test that skips is not a test that passes, and counting it as
> one is how a fault hides. Three tests here were skipping quietly. Rewriting
> them so they could not skip immediately exposed a genuine bug in the very
> thing they were meant to be checking — the skip had been covering it.

**Metric** — tests skipped in the release verifier.
**Current** — 0. **MET.**

**Target — 0. A skip is a failure.**

---

## Priority

If only three things get worked on:

1. **Generalisation (1.3)** — the September 30 fold-swap confirmation is
   complete: Qwen3-8B LoRA scores 69.28% on nineteen book-held-out novels versus
   72.54% on its nine development books (3.27-point gap). This configuration
   is inside the five-point criterion; other model-specific gaps remain
   open. Reproduce answered selection failures and unanswered windows on
   development material, with controls for currently correct answers. The
   saved reports lack raw responses and per-row prompt hashes, so they do not
   identify why blanks occurred. The retrospective audit in 1.3 confirms author
   separation for the frozen adapter splits; base-model pretraining exclusion
   remains unestablished. Do not tune on the nineteen-book holdout or repeat
   the completed matching-development run.
2. **Per-line duration spread (2.4)** — the narrator-controlled Japanese clone
   median already meets the goal; per-line spread remains open. The September
   30 grouping comparison produced 180 valid clips and improved paired duration
   at both seeds. Use its existing package for fluent Japanese listening before
   any product change or wider narrator confirmation. Matched-duration identity
   controls removed the earlier apparent ECAPA advantage; duration improvement
   is not a pronunciation, identity or listening pass. See the
   [completed Japanese comparison](docs/results/thunder-japanese-development-2026-09-30.md).
3. **Train/val contamination (2.7)** — the latest explicit shipped-library audit
   is September 29: **9 contaminated plus 1 unsplit**, not the older 15 or 21.
   Following the local verification noted in 2.7, review the existing candidate
   assets and unseen-volume comparisons before scheduling more training. Two
   remaining voices were already compared on September 30, with mixed results and no perceptual approval. Decide per
   voice what evidence or source data is still missing; do not infer that all
   remaining candidates need retraining or that any is approved for promotion.
   See 2.7 and the [completed voice comparison](docs/results/thunder-campaign-2026-09-30.md).

**Selection (1.2) was #1 on this list until 2026-08-08 and is now MET** — the
29.9% it was built on came from a model that does not ship. Re-measuring goals
before working on them has now twice been worth more than working on them.

**Earlier prompt-only work on 1.3 cost two attempts, and both missed the same
way.** Broad
sequence scored +2.33 points (p=0.054) and the targeted selector +1.33
(p=0.134), against a fixed gate of +3.0 and p<0.05. Both supplied more
CONTEXT. But 1.2 established that the roster already holds the right name
about 85% of the time while the model picks it 29.9% — a SELECTION failure,
not a context one. The later character-style selector also failed its gate,
while the 2026-08-24 LoRA training intervention produced the first large
held-out gain. The September 30 frozen-adapter confirmation now supplies that
never-trained-book comparison. The next intervention needs a diagnosed
failure on development material and fresh held-out confirmation, rather than
another prompt-only context arm or a repeat of the completed fold-swap run.

**Listening (7.1) already includes a non-owner rater** from September 13 and
English chapter/voice follow-ups from September 30. The unresolved work is
verifying a post-repair per-character instruction audio comparison and
obtaining appropriate listening coverage, especially fluent Japanese/Chinese
ratings. The arm-isolation code is already repaired; the older manifest's
“fixed” filename does not establish post-repair evidence (see 7.1). Reuse the unrated language-specific packages before another campaign.
The aligned Japanese and contextual Mandarin measures in 2.9 already exist;
listener calibration, not a missing fused evaluator, is the gap.

**Pronunciation (5.2)** has zero active replacements. Rate the existing
candidate takes before selecting a few demonstrated improvements; retain
case-sensitive matching and the ordinary-word collision guards. The measured
harm from blanket respelling rules out populating the dictionary indiscriminately.

**Japanese boundaries (5.4)** need a common definition of speech onset before
the alignment target can be judged. The September 28 lead-in audit showed
that file starts and speech starts disagree; repeating the rejected CTC or
text-grouping pilots does not resolve that truth problem. Hand-mark the
existing onsets or validate a shared onset rule first. The three-pass baseline
(5.3) is already answered and should not be listed as pending. Reliability 3.1
is MET after the 2026-08-16 unseen four-book current-path rerun completed all
807 chunks.

## Rules for changing this file

- A current value moves only with an artifact and a date.
- A target moves only with a stated reason.
- Never delete an OPEN goal because it proved difficult. Convert it, or record
  why it was abandoned.
- Do not add a target without evidence that it is reachable. `NO BASELINE` is a
  respectable status; an invented number is not.
