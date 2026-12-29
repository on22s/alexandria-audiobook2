# Troubleshooting

## Find the error

- The activity line under **Generate Annotated Script** shows what the run
  is waiting for, the attempt and the estimated time left. To check by API,
  use `GET /api/status/eta` or `GET /api/status/<task>`.
- For a background task, read the first error in `logs/api/<task>-latest.log`.
  **Reports** lists past runs, files and review checkpoints.
- For model replies, check `logs/llm_responses.log` and `logs/review_responses.log`
  for the finish reason, token counts and elapsed time. Match the `request=`
  ID to the neighboring `*.requests.log` to find the original request.
  These files can contain book text and provider details.

### Report a failure

In **Setup**, open **Speech engine** and select **Download failure log**.
The API equivalent is `GET /api/logs/diagnostics?download=true`.
The download includes `logs/api/diagnostics-latest.log` and one previous
file (`.previous`) if available. It covers recent failures only.
If the download is empty, check the server console for a full or read-only disk.

The records include the task and stage, exception type, traceback locations,
available status or exit codes, and hashed resource identifiers. They omit
exception messages, source lines, request bodies, credentials, book text
and full user paths.

For system and GPU details, expand **TTS timing, loaded models and support report**.
Choose **Refresh report** to review the [support report](../support-report.md)
before you download it. Neither download submits a report. Review attachments
for private information. Include your version or commit, what you did and when.
The [platform status page](https://github.com/on22s/alexandria-audiobook2/issues/3775)
explains how to help with systems outside the usual Linux AMD and Windows NVIDIA setups.

## Pinokio

If **Open Web UI** never appears, follow the [startup checks](../../README.md#troubleshooting).
The launcher waits for `start.js` to report the web address. Check for an
import error, port conflict, traceback or FastAPI startup error. Do not start
another copy to fix a busy port. `env_doctor.py` can identify a missing
`app/env` or a CPU build of PyTorch that replaced a GPU build.

### Incomplete Whisper installation

Stop a failed installer if Pinokio still shows it running. Select
**Repair bundled Whisper installation**. Check the install log if it fails again.
For a checksum mismatch or a modified or unpinned `whisper.cpp` source tree,
preserve the affected file or folder and move it aside before retrying.

The installer keeps the app environment and book data. It clears the incomplete
status after it verifies the source and model and starts `whisper-cli`.
The menu's file check alone cannot verify an older model's checksum.

### Pinokio updates

An update checks free space, starts the replacement app and tests the GPU
on supported systems. If space runs out, check the reported shortfall.
If an update stops or fails a check, start with the existing environment or
try **Update** again. Keep the `.python` folder. Reinstall any extra packages
you added to `app/env` yourself.

- When a new install fails its check, Pinokio can retry with Python 3.12
  and older PyTorch. On an Intel Mac, both attempts use the same versions.
- If the replacement loses GPU or `llama_cpp` support, the installer keeps
  the working environment and defers another attempt for 30 days.
  For an old Python 3.10 or 3.11 environment, it can first retry with
  Python 3.12. This can download PyTorch again.
- On Linux with AMD graphics, the Preparer has its own `preparer_env`.
  Pinokio updates it after the app. If that step fails, the updated app
  still works and the Preparer keeps its old environment.

To return to the previous environment, act before the next update removes
the backup. Restore it before installing an older app that cannot use Python 3.14.

1. Stop Alexandria. Check that `app/.env-previous` holds the old environment.
2. Move `app/env` aside and rename `app/.env-previous` to `app/env`.
3. If Pinokio also replaced the Preparer, check for `.preparer_env-previous`
   at the repository root. Move `preparer_env` aside and rename the backup
   to `preparer_env`.
4. To delay the next Python upgrade for 30 days, create an empty
   `app/.env-wait` file. Otherwise **Update** tries the upgrade again.

## Books and saves

### A saved book will not open after a crash

Loading or saving a book replaces several files together. The app keeps a journal of each
switch, so if one is interrupted (a crash, a power cut, a full disk), the app finishes it or
undoes it the next time the book opens. Usually you never notice.

If the book's files no longer match the journal, for example because another program edited
one mid-switch, the app will not guess which version is right. It refuses to open the book,
and **Workspace** shows which commands to try. Run them from the Alexandria folder with the
app's Python:

```bash
python app/book_state_recovery.py inspect --hash
python app/book_state_recovery.py finish
python app/book_state_recovery.py quarantine --accept-current-files
```

- `inspect` only looks. It shows what the switch was doing, which files differ from what it
  expected, any set-aside folders, and anything a crash left behind.
- `finish` runs the same recovery the app would, right now.
- `quarantine --accept-current-files` is the last resort. It keeps the book's files exactly as
  they are now and moves the journal and working folder aside into a
  `.book-switch-quarantine-*` folder. Nothing is deleted.
- If the app says the journal is from an older version, use
  `migrate-legacy --trust-journal-hashes`.

Leave any `.book-switch-*` folder alone until you are sure no switch is running. A folder left
by a crash before its journal was written is never cleaned up automatically, so once the book
opens normally you can delete it yourself. [Interrupted book saves and
switches](../../docs/guides/BOOK_SWITCH_RECOVERY.md) covers every crash state, the **Workspace**
summary, and the exit codes.

## Script generation

### Generation fails or produces garbage

- Check that the language-model server is running and reachable at the **Base URL**; click
  **Test Connection** in Setup.
- Check that the **Model Name** matches the model the server has loaded (the refresh button
  lists them).
- Read the model's actual reply in `logs/llm_responses.log` (generation) or
  `logs/review_responses.log` (review), and the request behind it in the matching
  `.requests.log`.
- Use a model from [Which model for your card](Which-Model-For-Your-Card.md), keep the JSON
  schema on, and set reasoning to *low*.

### Reasoning ("thinking") models

Set **Reasoning effort** to **low** and let the server cap the budget.
Leave `<think>` out of the banned tokens. See [the measured settings](Setup-and-Serving.md).

### A model loaded with too little context

A request can exceed any loaded context size; 8k is not inherently broken and 32k is not
always safe for your VRAM. Count the prompt, response and reasoning budget together.

- Read the server error and token counts before changing settings.
- Reduce the affected request's text, line count or review window, or increase context if
  the model and available memory support it.
- LM Studio's optimizer uses model-specific guarded profiles with an 8,192-token local
  fallback; it does not always select 32k.
- Follow [Choosing a context size](Setup-and-Serving.md#choosing-a-context-size), then run
  **Test this book with the LLM**. A sample pass does not prove every later chunk will fit.

### "Idle" for a long time

Read the activity line: it names the step, the unit, the attempt, and what it is waiting on (the
model, a rate-limit backoff, a retry).

- If the display stops changing for several minutes, test the server from Setup.
- If you chose **Pause and wait for me** under **When retries run out**,
  click **Resume** when you are ready.

### Pause is greyed out

On Windows the app cannot suspend the worker process, so Pause is disabled there. Cancel and
**Resume failed run** still work.

### Character names are inconsistent

- The cast list is carried from request to request to keep names consistent.
- Use **Find Nicknames** and **Edit aliases** so different names for one person share a voice.
- You can fix names by hand in the Editor.

### No API at all

Set **How requests are sent** to `manual`. The app writes each request to
`manual_llm/pending.json`, and the Script tab shows a panel where you copy the prompt and paste
the reply.

## Speech generation

### The model download fails or is very slow

- Check the Editor log. If a Hugging Face download stays at 0%, check
  the network and proxy settings.
- **China or restricted networks:** point downloads at a mirror before launching:

  ```
  HF_ENDPOINT=https://hf-mirror.com
  ```

  or add it to `start.js` in the `shell.run` parameters:
  `env: { HF_ENDPOINT: "https://hf-mirror.com" }`.
- **Rate limits (HTTP 429):** create a free [Hugging Face account](https://huggingface.co/join)
  and set `HF_TOKEN` to your access token.
- **A half-finished download:** delete the partial file in the Hugging Face cache and try
  again. `download_model.py` fetches the weights outside the app.

### The model fails to load

- Read the first traceback in `logs/api/audio-latest.log`.
- Make sure there is enough GPU memory (see the README's [GPU compatibility](../../README.md#gpu-compatibility)).
- Try the slower **CPU** option under **Device**.
- On an AMD APU the app uses fp32 automatically; if you forced `bf16`, remove it.

### A clone voice doesn't work

- Check that the reference audio exists at the configured path.
- The reference text must be an exact transcript of the audio.
- Use clean audio, 3–30 seconds long (7–15 seconds recommended for stability; references under about 7 seconds give an unstable voice, and clips under 3 seconds or over 30 seconds are refused).
- Make sure the designed voice was **saved**, not just previewed.

### A LoRA adapter isn't found

- Check that training finished (Training tab).
- Check that `lora_models/<adapter_id>` exists under the
  [data folder](../guides/PROJECT_STRUCTURE.md#output-files).
- Refresh the adapter list in the Voices tab.

### A trained voice never stops talking

This is a defect in the trained voice (goal 2.3), usually from too high a learning rate or
overfitting. The stop check catches it before promotion. Use a shipped voice for that character
meanwhile, and retrain at a learning rate of 1e-6 (see the [Training guide](Training-Guide.md)).

### Voice Design glitches

- Avoid contradictions between the description and the instruction ("calm gentle voice" with
  "screaming furiously").
- Keep the description about the voice itself (age, gender, quality), and leave emotion and
  delivery to the instruction.

### External TTS server

- In `external` mode, make sure the Gradio TTS server is running at the configured URL.
- External mode renders one line per request; use `local` mode for batched rendering.

## Performance

### Rendering is slow

1. Click **Auto-Configure** in Setup.
2. Turn on **Compile Codec** for long runs. After a 30 to 60 second warm-up,
   decoding can run three to four times faster.
3. Turn on **Sub-batching** to reduce padding.
4. Raise **Parallel Workers** if memory allows.
5. A language model on the same card uses some of that memory. If yours runs
   elsewhere, open **Provider request options** and set **Runs on this machine's GPU?** to **No**.

See [Batch generation](Batch-Generation.md).

### Out of memory

- Lower **Parallel Workers** and **Max Items/Batch**.
- Close other programs that use the GPU.
- The memory check refuses a batch it cannot fit, so running out of memory in the middle of a
  run usually means another process took the card after the check.
- LoRA training needs the GPU to itself; the app unloads its models automatically.
- Switching between voice types can briefly need extra memory while a model loads.

### The second batch hangs or fails

This is GPU memory fragmentation. The app clears memory between sub-batches to prevent it. If it
still happens, reduce the batch size or restart the app between large runs.

### MIOpen warnings (AMD)

MIOpen workspace warnings on AMD GPUs are handled automatically and do not affect quality or
speed.

## Audio output

### Broken or tiny MP3 files (428 bytes)

Check whether FFmpeg can encode MP3. Start the app in Pinokio or activate
`app/env` to use the installed copy. The Editor flags broken audio on its line.

To check the available MP3 encoders, run this command.

```bash
ffmpeg -encoders 2>/dev/null | grep mp3
```

### Audio quality

- Use clean 3–30 second references for cloning (7–15 seconds recommended for stability).
- Try a different seed for Custom voices (or leave it empty for random).
- Check the instructions: contradictory ones, or ones that describe the body rather than the
  voice, lower quality. Words that describe the voice itself ("deep", "raspy") fight the chosen
  voice; the identity anchor removes them.
- For LoRA voices, make sure the training data had emotional variety.

### Garbled characters in the text

- Upload repair fixes common encoding problems.
- If a book still shows `â€™`, correct the line in the Editor.
- Make sure input files are UTF-8.
- Pictographic kana and other unspeakable characters are removed before the TTS on purpose.

## Training

### The loss stays high (above 10)

- Check that the WAV files are valid, not corrupted.
- Check that `metadata.jsonl` has the right transcript for each clip.
- Check that the reference audio exists and is clean.
- **Do not raise the learning rate** to force the loss down: at 5e-6 voices never stop talking.

### The voice sounds flat after training

- Check whether the training samples cover different emotions.
- Rebuild the dataset with varied emotion and text pairs (happy, angry, sad, whispered,
  shouted).
- Try a lower LoRA rank (8–16) to keep more of the base model's expressiveness.

### Training crashes or hangs

- Training needs the GPU to itself; the app should unload its models first.
- Read the first CUDA or ROCm error in the log.
- Try a smaller batch size or fewer gradient-accumulation steps.

## Windows

### File-locking errors

Windows can lock JSON files during parallel reads and writes. The app writes files atomically
and retries with backoff. If errors continue:

- lower **Parallel Workers**;
- close editors or file explorers that have project files open.

## Checking your installation

```bash
cd app
python run_isolated_api_tests.py          # model-free checks in a throwaway copy
python run_isolated_api_tests.py --full   # generation requires a GPU and a language model
```

It starts its own copy of the app with an empty data folder, so your books and voices are not
touched. Passing quick mode verifies only the model-free paths it exercises; generation
can still fail because of app code, model loading, GPU resources or provider integration.
Inspect the failing task's logs. See [Home](Home.md#checking-an-installation) for testing an
app that is already running.
