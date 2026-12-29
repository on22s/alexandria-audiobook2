# Web interface

Start in **Workspace** to see the current book and pick a task.
For a short practice run, follow [Your first audiobook](../../README.md#your-first-audiobook).
The numbered tabs cover one book. Open **Advanced** for tools such as Casting,
Designer, Preparer, Dataset, Training, Voice Lab and Reports.

The header shows the running build and GPU memory use. The theme button cycles
through Light, Night, Super Night, Cyberpunk, Bread, Leek, PC-98 Light and PC-98 Dark.
Hover over a setting or focus its label for half a second to see help and any
measured recommendation. Press Escape to dismiss it.

## Setup

Use **Find a setting** to search labels and help text. **Preview changes**
shows pending edits before you click **Save Configuration**. To get a desktop
alert when a background task finishes, select **Enable task notifications**.

### Interface language

English is the default. The picker marks machine translations in Simplified
Chinese (`zh-CN`), Japanese (`ja`) and Latin American Spanish (`es-419`)
as drafts until a native speaker reviews each one. Safety messages include
the English original. Task logs and subprocess output stay in English.
**Pseudo-English** expands labels to test the layout.

The browser stores this choice locally and shares it with tabs on the same
origin when storage works. Unsupported locales fall back to English and
keep the layout direction. The choice leaves the book language, speech,
transcription, configuration values and technical identifiers alone.

### Connection

**Local** and **Remote** keep separate URLs, keys, model names and request
settings. Use `env:NAME` for a key in an environment variable.
**Test Connection** shows a reply. For LM Studio, **Optimize LM Studio settings**
chooses a context size and parallel slots subject to memory checks.
**Remote SSH host alias** lets the app inspect and tune a remote LM Studio
server. See [Setup and serving](../wiki/Setup-and-Serving.md).

Open **Provider request options** to set custom headers or a custom request
body as JSON. Choose **Reasoning effort** for the provider. The app can use
the reasoning trace to count tokens if the server omits the count.
Leave the JSON schema on and keep `<think>` out of **Banned Tokens**.

- For HTTP, check **Runs on this machine's GPU?**. A local model on the
  speech GPU blocks concurrent speech generation. Select **No** for a hosted
  API, a CPU server or a second machine. Check the other profile before
  enabling failover. That provider can receive the request after retries run out.
- For manual replies, set **How requests are sent** to **Manual**.
  In **Script**, click **Copy prompt**, paste your answer and click
  **Submit reply**. The [request files](PROJECT_STRUCTURE.md#output-files)
  pair each answer with its request.

### Speech engine

**TTS Language** can detect the language or use English, Chinese, French,
German, Italian, Japanese, Korean, Portuguese, Russian or Spanish.

| TTS mode | Voice options and settings |
|---|---|
| Local Model (built in) | CustomVoice supplies nine presets. Base handles clones and LoRA voices. VoiceDesign uses a description. Use local mode for ensembles. |
| External Server | Use CustomVoice or Clone. Set **TTS Server URL** or enter one Gradio URL per line in **Server pool**. Each worker has a client lock. Set **External call timeout** here. |
| Apple MLX | On Apple Silicon, try this experimental mode for custom, cloned, designed or LoRA voices. |

**Device** offers Auto, CUDA GPU 0, CUDA GPU 1 or CPU. On Apple Silicon,
Auto uses the CPU for the local model. You can set `mps` in `config.json`,
but the [M4 test](https://github.com/on22s/alexandria-audiobook2/issues/1650)
found it slower and less accurate. Choose **Parallel Workers** and **Batch Seed**
with [batch generation](../wiki/Batch-Generation.md) in mind.

### Expert settings

Turn on **Expert settings** in the sidebar to see these panels.

| Panel | What you can change |
|---|---|
| Limits & retries | Set request and connection timeouts, the minimum request interval and API retries. For retry delays, set the initial backoff, multiplier, maximum and jitter. Choose whether to fail the chunk or pause when retries run out. Check [request budgets](LLM_REQUEST_BUDGETS.md) for token limits. |
| Audio & timing | Set pauses in milliseconds for a speaker change or the same speaker. Under **Advanced local rendering and batching**, set codec compilation, batch order, sub-batch size and length ratio, maximum items and new tokens. Check recovery settings here. |
| Generation | Set baseline response tokens, temperature, Top P, Top K, Min P, presence penalty, banned tokens and whether to merge consecutive narrator lines. |
| Script strategy | Set dialogue detection, bracketed paragraphs, text and lines per request, surrounding context, segment output ratio, temperatures, rescue windows and retries. See [how the app divides text](../wiki/Script-Generation.md#how-the-text-is-divided). |
| Prompt studio | Edit the [speaker prompt and review templates](../wiki/Script-Generation.md#prompts). |

## Script

![Script tab with the text preview, model test and generation controls](../screenshots/script.png)

Use **Select Book/Novel** or reuse an upload. For first-person narration,
enter the character's exact name. Review the options to merge duplicate
names and strip known translator front matter.

- [Calibre OPDS](../calibre-opds.md) lets you browse one configured catalog.
  Preview the EPUB metadata, capture the file, confirm the import and select it
  in existing uploads. The OS credential store holds catalog credentials.
  Review each destination on another origin.
- [EPUB import snapshot](../epub-extraction-report.md) shows file and text
  hashes, spine order and extraction decisions without editing the book.
- [DOCX preview](../docx-preview-design.md) requires you to accept the exact
  extracted text for one book. Policy v2 supports ordinary metadata and
  checked style inheritance. It rejects unsupported structures. Tests do
  not establish compatibility with every Word or LibreOffice export.
  The app keeps the original, derived text and receipt separately.
  Inspect the file names, sizes, incomplete groups and storage location
  before an offline backup or removal. Inspection cannot delete files.
- **Batch Mode** accepts TXT, Markdown and EPUB. Sort alphabetically or
  numerically in either direction, or reverse the order. Choose what to do
  **When a saved script already exists**.

**Test this book with the LLM** samples the book. Later requests can still
fail. During generation, **Plan** shows the expected calls. The activity
line reports the pass, unit, attempt, wait reason and, after some progress,
the estimated time left. **Save snapshot** keeps the finished part as a
script. **Resume failed run** uses the checkpoint. **Start over** discards
saved progress for this text. On Windows, cancel and resume instead of pausing.

Use [script review](../wiki/Script-Generation.md#reviewing-a-script) for
context, nicknames and aliases. [Speaker-label review](../speaker-label-review.md)
compares saved references without model calls. Check the suggestions before
saving aliases. In **Saved Scripts**, save, audit, load or delete a script.

## Voices

Use **Hide ready** to focus on unfinished cards. **Alias of** lets two
names share a voice. A **Style timeline** changes a character's style
at a chosen line. See [voice types](../wiki/Voice-Types.md) for the
identity anchor and how to apply voice changes.

- **Generate Personas** fills missing voices by default. You can include
  all characters or save the current voices to the library first.
  In **Advanced**, set the batch size or choose **Run one part at a time**.
  Stop after **Personas** to cast the voices yourself, or edit **Voice
  descriptions** before **Voices**. For a paused run, choose
  **Validate & save** or **Validate & resume**.
- **Suggest LoRA Voices** matches characters to adapters. Choose **Apply all**
  or **Dismiss** after you review the candidates.
- When importing a clone, record the transcript, source and rights.
  Use a clean clip of 3 to 30 seconds, preferably 7 to 15.
  Adjust **Cleanup gain** (1.0 keeps the level) or select **Remove DC offset**.
  Click **Prepare cleaned candidate**. Compare Original and Candidate before
  you click **Accept cleaned candidate**. See [voice references](VOICE_REFERENCE.md).
- For a series, open **Series Cast**, choose **New**, then **Save to cast**.
  Use **Apply cast** or **Apply to multiple books** for later volumes.
  For a single reader, expand the narrator and book-wide voice controls.
  Select **Use one voice for the whole book**, pick an assigned speaker
  and check the preview before applying it.

## Editor

Open the shortcut badge for **Editor Keyboard Shortcuts**. Space plays or
pauses. The up and down keys select a line. Press E to edit text or R to
render the line again. You can insert or delete lines and change speakers
or delivery instructions. **Regenerate All** replaces every line.

- In **Editor tools**, choose **Generate by chapter** to see a progress map.
  For a smaller repair, use **Repair audio by chapter and speaker**.
  Preview the selected lines before rendering.
- **Pronunciation** lets you choose how to read ambiguous dates and
  [correct individual words](../wiki/Editor-&-Export.md#correcting-one-pronunciation).
  The English homograph scan checks exact occurrences of *lead*, *read* and
  *wind*. It requires English as the resolved speech language. Review the
  meaning and approve a replacement before saving it.
- Save or discard edits before you open **Saved-line preparation preview**.
  It shows how the current settings would prepare the saved text without
  loading a model. Refresh it after changing a line, voice, rule or setting.
  For the actual take, check **Speech input and saved evidence**.
  The [recorded-input inspector](../recorded-speech-input.md) reports missing,
  invalid or stale evidence. It cannot recreate missing traces.
- **Suggest gap** previews a pause for the exact `NARRATOR` label and attached
  named-speaker tags within an export chapter. It preserves explicit pauses,
  including zero and stored null values. Confirm to change only the saved
  pause. Merge or export again without regenerating speech.
- In the [take review queue](../take-review-queue.md), **Check Voices**
  compares recordings with the speaker reference. Use **Show only drift in table**
  to filter the results. Check missing evidence separately. **Review retained takes**
  lets you compare candidates without saving edits. Choose **Check & restore**
  to restore an eligible snapshot.

## Result

Play or download the MP3. **Cancel Merge** stops a merge in progress.
**Download All (zip)** includes the MP3 and M4B when available.
[Editor and export](../wiki/Editor-&-Export.md) covers individual lines,
chapter files and Audacity tracks by speaker.

- For **Export M4B**, review any EPUB title, author and cover suggestions
  before applying them. Set the narrator, year, description, cover image
  and chapter markers. You can make one chapter per chunk.
- For **Export chapters**, choose a filename template, number padding,
  format, book, series and volume. Select chapters or individual chunks.
  Review **Changed only** and **Require ready**, then use **Preview names**.
  Save a preset for the next book.
- **Send to Audiobookshelf (manual)** uses a server URL and an API key
  in the OS keyring. Pick the library and folder. Preview the destination,
  send the finished MP3 or M4B and verify delivery.

## Advanced tools

| Tab | How to use it |
|---|---|
| Designer | Enter **Voice Description** and **Sample Text**. Click **Generate Preview**, name the voice and click **Save Voice**. Edit the saved voice or use it as a clone reference. |
| [Preparer](PREPARER_GUIDE.md) | Align a WAV recording with EPUB or TXT. For several files, choose **Batch Mode**. Set the source threshold, starting word, chunk size, minimum duration and whether to keep unaligned clips. You can disable automatic anchoring or resume from `dataset_temp/`. |
| [Dataset](../wiki/Dataset-Builder.md) | Create a dataset and add rows. Use **Generate Pending** or **Regen All** with the root description, global seed and reference sample. Import or export JSON, or save the set for training. |
| [Training](../wiki/Training-Guide.md) | Upload a ZIP or build a dataset. Name the adapter. Check the language, epochs, learning rate, batch size, LoRA rank and alpha, and gradient accumulation before training. Test with text and an instruction, compare blind, then keep the rollback receipt when promoting a voice. |
| [Voice Lab](lora.md) | Point to one subfolder per narrator and set the EPUB search folders. Use **Inspect** before **Run Pipeline**. You can pause, cancel, copy or download diagnostics. |
| Reports | Open **Runs** for files and history or **Review Checkpoints** for saved progress. **Explain this report** sends the selected report to your configured model. In **Benchmark**, check a manifest with **Preflight** before **Start**. Use `stage`, `targets`, `fixtures` and `settings` for environment, language model, speech or training tests. |

In Preparer, set the confidence and minimum signal-to-noise ratio.
[Other languages](PREPARER_GUIDE.md#other-languages) need a multilingual
speech recognition model. Optional enrichment uses the model at
**Enrichment LLM Model Path** for speaker, narration style and emotion.
**Speaker Diarization** requires a Hugging Face token and `pyannote.audio`.
Pinokio installs the package in the separate Linux AMD Preparer environment.

For a library, [prepare and deduplicate the clips](BATCH_PROCESSOR_GUIDE.md)
before batch training. Voice Lab's **Quality** step warns about poor clips
and duplicates. **Train** uses a target loss, maximum epochs and LoRA rank
per voice. **Profile** uses audio measurements and the profiler model.
Preview the proposed names in **Name** before renaming files.
