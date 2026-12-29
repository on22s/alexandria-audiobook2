# Script generation

A language model turns the book's text into a script: a list of lines, each with a speaker and
a delivery instruction for the voice.

## The pipeline

1. In **Script**, upload a TXT, Markdown, EPUB or supported DOCX file.
   The app extracts plain text from EPUB and DOCX. For DOCX, review and
   accept the preview first. Batch mode excludes DOCX.
2. Choose **Generate Annotated Script**. The app runs three passes.
   1. **Split** separates narration and dialogue. In Setup, use
      **Step 1: dialogue detection** to select a method.
      - **Quote marks first, model for the rest** uses clear quote boundaries
        that pass validation. It asks the model about other passages.
      - **Quote marks only** skips the model.
      - **Quote-aware** can keep quoted terms in narration and refer
        ambiguous passages to the model.
      - **Model only** asks the model for every passage.
   2. **Attribute** uses the cast list and surrounding text to assign speakers.
   3. **Instruct** adds a delivery note to each line.
3. Use **Review Script** to check for common mistakes.
4. Open **Voices** to see a card for each speaker.

For standalone `[...]`, `<...>`, `《...》` or `【...】` paragraphs, turn on
**Expert settings** in Setup. In **Script strategy**, open **Bracketed
paragraphs**. Choose narration, speech or the `SYSTEM` voice for this book.
You can also let the first pass label any line `SYSTEM`.

Each pass is checkpointed. A run can be paused, resumed after a crash or power cut, saved as
a snapshot of the finished part, or started over without losing your settings. The activity
line under the **Generate Annotated Script** button shows the current step, unit, attempt and time left.

Before generation, **Review character identities and source quotes** lets you
approve stable character identities, aliases and source evidence for this book's
cast. It supports explicit import reconciliation, merge/split decisions and exact
undo. See the [character roster guide](../character-roster.md) for the workflow,
source coordinates and recovery behavior.

To trace a run, start with [script
generation](../../app/routers/ruijerd_script_generation.py). [The three-pass
driver](../../app/three_pass_generate.py) uses `app/sylphiette_*.py` to plan the work
and save progress. For a review that will not resume, see [review
checkpoints](../../app/cliff_review_checkpoint.py).

## Upload completion and recovery

An upload becomes reusable only after its text is fully written. EPUB imports
also finish their provenance companion before making the text available. Pending
files stay private and count against the upload storage limit. Existing uploads
are reused by content or preserved under their original names when names collide.

Once a completed source is visible, cancelling its upload request or failing to
select it as the active book leaves that source available. Another request may
already have selected it. A completed provenance update to a reused source is
also retained; a failure before writing it preserves the previous provenance.
The error response does not mean the source was deleted. Check reusable uploads
before uploading again. Selection validation failures leave the prior book unchanged.
A late disk error or cancellation can arrive after a selection was saved; refresh
and check the current book before retrying.

A process crash before publication can leave a private `.source-upload-*.part`
file and an unpaired `*.publication.json` companion. They remain quota-counted,
are not offered as reusable sources, and are not automatically deleted. A retry
skips an orphaned companion instead of attaching it to unrelated text. To recover,
stop AA2 and preserve copies of these files for inspection, then re-upload the
original source. Do not rename a private stage into the reusable library: it may
contain only part of the upload. Remove retained files only after confirming no
active or saved work depends on them and preserving anything needed for recovery.

Publication requires an atomic move that refuses an existing destination. The
implementation uses Windows rename, Linux `renameat2(RENAME_NOREPLACE)`, or
macOS `renamex_np(RENAME_EXCL)`. An unavailable operation or unsupported filesystem
fails without falling back to an overwrite or a partially visible copy. Native
CI exercises complete publication, collisions and process-death boundaries on
Linux, Windows and macOS; this is not a power-loss or every-filesystem guarantee.

## Script format

The script is a JSON array:

```json
[
  {"speaker": "NARRATOR", "text": "The door creaked open slowly.", "instruct": "Calm, even narration."},
  {"speaker": "ELENA", "text": "Ah! Who's there?", "instruct": "Startled and fearful, sharp whispered question, voice cracking with panic."},
  {"speaker": "MARCUS", "text": "Haha... did you miss me?", "instruct": "Menacing confidence, low smug drawl with a dark chuckle, savoring the moment."}
]
```

- `speaker` identifies the narrator (`NARRATOR`) or a character in the
  cast. Check `UNKNOWN` lines during review and correct aliases as needed.
- `text` holds the words to read. Put tags such as "she said" in narration.
  The speaker field identifies dialogue, so the script can omit quote marks.
- `instruct` holds the third pass's delivery note, typically one or two
  sentences of about 8 to 15 words. Where supported, the speech engine adds
  the speaker's [identity anchor](Voice-Types.md#identity-anchor-and-style-timeline)
  when it renders the line.

## Writing good instructions

Use `instruct` to describe the sound you want.

1. **Emotional tone.** The character can sound furious, fearful, triumphant,
   hollow, desperate or amused.
2. **Delivery.** Try a whisper, a low drawl, clipped words or rising intensity.
3. **Vocal quality.** Describe a change such as a cracking, tight, breathy
   or strained voice.

Not every line needs all three. A low-stakes line can be simple ("Casual, offhand remark.");
save the rich, layered instructions for emotional peaks.

**Good examples**

- `"Cold fury, barely contained, voice tight."`
- `"Bright eager excitement, words tumbling out."`
- `"Menacing confidence, low smug drawl with a dark chuckle."`
- `"Devastated, voice cracking, struggling to hold composure."`
- `"Sharp whispered warning, urgent and hushed."`

The narrator defaults to `"Neutral, even narration."` Change the tone when the
scene changes. For example, use `"Tense, clipped narration."`, `"Quiet, somber
narration."` or `"Wry, light narration."` Keep that tone across the scene.

**Avoid**

- Physical actions such as "trembling" or "leaning forward". Describe what the listener hears.
- Two words that mean the same thing ("sneering contempt, dripping with disdain").
- Weak qualifiers such as "slightly" or "a bit".
- Bare speed words such as "fast" or "slow". Try "urgent intensity" or
  "heavy, weighted delivery".
- Words that describe the voice itself ("deep", "raspy"). They fight the chosen voice; the
  voice's identity anchor removes them.

**Voice descriptors that work:** voice cracking, hollow, seething, flat, low, cold, numb,
drained, gravelly, tight, raw, breathy, hushed, booming, clipped, strained. The
[Voice reference](Voice-Reference.md) has a much longer vocabulary.

### Non-verbal sounds

Write sounds as pronounceable words with a matching instruction.

- gasps: "Ah!", "Oh!" with an instruction such as "Fearful, sharp gasp.";
- sighs: "Haah...", "Hff...";
- laughter: "Haha!", "Ahaha...";
- crying: "Hic... sniff...";
- exclamations: "Mmm...", "Hmm...", "Ugh...".

Speech preparation removes bare tags and unpronounceable symbols such as pictographic kana.

## Language-model settings

Set these in the Setup tab:

- **Base URL**, **API Key** (`local` for a local server, or `env:NAME` to read an environment
  variable) and **Model Name**.
- Set **Reasoning effort** to **low** for reasoning models. Leave `<think>`
  out of the banned tokens.

### Sampling defaults

| setting | default | notes |
|---|---|---|
| Temperature | 0.6 | general setting |
| Step 1 / 2 / 3 temperatures | 0.1 each | the three passes use their own temperatures |
| Top P | 0.8 | |
| Top K | 0 (off) | |
| Min P | 0 | |
| Presence penalty | 0 | |
| Banned tokens | empty | comma-separated; leave `<think>` out |

Most [speaker benchmarks](Results.md) use temperature 0. Check each run's
settings before you compare results.

### How the text is divided

- **Step 1: text per request** defaults to 3,000 characters in Setup.
- **Step 2** sends 25 lines per request by default. The `michel2_full`
  prompt adds about 2,000 characters of surrounding text. To reproduce
  the earlier setup from before September 19, 2026, set the extra text to 0.
- The cast list is carried from request to request so names stay consistent.
- If a request fails, **context rescue** retries it with wider windows (2,000, 4,000 and 6,000
  characters, two retries each).

## Reviewing a script

**Review Script (Optional)** asks the model to check five kinds of mistake.

1. Move speech tags such as "said he" into separate `NARRATOR` entries
   without dropping words.
2. Return narration assigned to a character to `NARRATOR`.
3. Give dialogue hidden in narration to the speaker.
4. Merge short, consecutive narrator lines from the same scene.
5. Replace physical actions with vocal directions and keep valid instructions.

**Contextual Review (+/- N entries)** processes the script in overlapping windows (4 lines either side by
default), so the model sees the surrounding lines. It is more accurate for speaker and tone
consistency.

**Labels-only review** (opt-in: `prompts.review_labels_only: true`, or
`review_script.py --labels-only`) asks only for each line's speaker and delivery note and
never rewrites the text, so a changed comma or a moved speech tag can no longer cost a batch
its speaker fixes. It cannot split or merge lines; the normal review still can
([details](../features/labels-only-review.md)).

**Batch review** can review a whole series of saved scripts at once, optionally finding
nicknames first and running two passes (forward, then backward).

Related tools: **Find Nicknames** discovers alternative names for characters, and **Edit
aliases** lets you correct them, so "Betty" and "BEATRICE" share one voice.

## Prompts

In **Setup**, turn on **Expert settings** and open **Prompt studio**.

1. Choose a **Step 2 prompt preset (speaker attribution)**. The names match
   [the benchmark recipes](../../RECIPES.md). The default is `michel2_full`.
2. Edit the system prompt, user instruction or worked example.
   **What the model will see** previews the exact messages for step 2.
   API clients can use `POST /api/prompts/attribution_preview`.
3. Click **Save preset and Setup** to keep the preset in `config.json`.
   To remove one, use **Delete preset and save Setup**.
   **Reset to Defaults** reloads the files without restarting the app.

To change the review pass, edit **Review System Prompt** and
**Review User Prompt Template**. Each template separates the system message and user message with
`---SEPARATOR---`. Keep the placeholders for that step.

| Step | Default file | Placeholders |
|---|---|---|
| Split | [default_prompts_segment.txt](../../app/default_prompts_segment.txt) | `{chunk}` |
| Assign speakers | [default_prompts_attribute.txt](../../app/default_prompts_attribute.txt) | `{roster}`, `{batch}` |
| Add delivery notes | [default_prompts_instruct.txt](../../app/default_prompts_instruct.txt) | `{batch}` |
| Review | [review_prompts.txt](../../review_prompts.txt) | `{context}`, `{batch}` |

The [prompt variants](../../app/attribution_prompt_variants.py) change the
request format. For example, `michel2_shot` adds a worked example.
`michel2_spoken` asks about spoken lines only. In a
[three-book comparison](../features/spoken-only-attribution.md) on Qwen3-14B
without an adapter, it scored 70.1% versus 63.6% and took about a third
of the time for step 2. Each score belongs to the prompt the test used.
Serve an [adapter with its training prompt](Prompts-and-Adapters.md).

### Books in other languages

The default prompts are written for English. For other languages, adapt them to that
language's conventions (French guillemets « », Japanese brackets 「」, and the usual ways of
attributing speech) and set **TTS Language** to match.

## Which model to use

See [recommended models by GPU memory](Which-Model-For-Your-Card.md)
and [prompt scores](Results.md#prompt-comparisons).

- **Qwen3.8-27B** at UD-Q3_K_XL is the most accurate local model that fits a 16 GB card.
- **Qwen3.6-35B-A3B** is the fast choice: about as fast as an 8B model, about 11 points more
  accurate.
- **DeepSeek v4-pro** (hosted) is the most accurate model measured.

## Saved scripts

Scripts are saved and loaded from the Script tab's **Saved Scripts** section:

- **Save Current** keeps the script and its voice settings in `scripts/`.
- **Load** restores them, so you can keep editing or regenerate specific lines.
- **Audit** checks a saved script without changing it and lists blocking issues and items for manual review.
