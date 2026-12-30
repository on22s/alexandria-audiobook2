        // ── Field help (ⓘ tooltips) ───────────────────────────────────
        // One entry per static field id across workflow tabs, advanced tabs and
        // shared dialogs. `what` says what the control does. `recommend` appears
        // only where a measurement backs it, and then `source` names that
        // measurement (a PR, a RECIPES.md section, or the code that enforces
        // it); everything else states the default and when to change it.
        // tests/test_field_help.py fails if a visible control on those tabs
        // has no entry, or if a recommendation has no source.
        /** @type {Object<string, {what: string, recommend?: string, source?: string}>} */
        const FIELD_HELP = {
            'roster-import': {what: 'Choose an exported approved character roster. Review every imported identity and quote against the selected book before approval.'},
            'roster-survivor': {what: 'Choose which selected existing identity survives a merge. Other merged identities are retired.'},
            'roster-split-name': {what: 'Name the new character when splitting one selected identity. Supply a supporting source quote before approval.'},
            'roster-split-new': {what: 'Retire the original identity and allocate two new identities for this split. Leave off to keep the original identity for one character.'},
            'roster-consent': {what: 'Confirm that you reviewed the proposed identities and exact source locations. Edits invalidate this confirmation.'},
            'setup-expert-toggle': {what: 'Show the advanced Setup categories: limits and retries, audio and timing, generation, script strategy and prompt studio. Switching it off changes no setting and saves nothing.'},
            'setup-pixel-toggle': {what: 'Show or hide pixel art, including theme mascots and scenes on tabs. The change takes effect immediately in this browser.'},
            'setup-settings-category': {what: 'Choose which Setup category to display. Edits in other categories are retained. Save Configuration applies all edited categories.'},
            'setup-settings-search': {what: 'Find available Setup settings by their labels and explanations, then jump to the original control. Does not search field values or save settings.'},
            'setup-ui-locale': {what: "Choose the language of this Setup pane and the app shell: English, Chinese, Japanese, Spanish or the layout-test Pseudo-English. Help text, task logs, safety warnings and other tabs stay English until their phase ships. Preserves counts, config values and book/TTS/transcription language."},
            'translated-edition-pair': {what: 'Choose one installed language pair for the translation preview. Only directly installed pairs are listed; nothing is downloaded and no language setting changes.'},
            // Setup: LLM connection
            'llm-mode': {what: 'Which LLM profile is active: Local (this machine) or Remote (a server elsewhere). Each profile keeps its own address, model and limits.'},
            'llm-url': {what: 'Address of the OpenAI-compatible server (LM Studio, llama.cpp, Ollama, a hosted API), ending in /v1.'},
            'llm-key': {what: 'API key sent with each request. Local servers usually accept any value. Use env:NAME to read it from an environment variable instead of saving it.'},
            'llm-model': {what: 'Model name sent with each request. It must match a model the server has loaded or offers.'},
            'llm-context-length': {what: 'Profile token budget for prompt and reply. A lower detected context still wins. Reducing this caps requests; it does not unload the model or free GPU memory.'},
            'llm-max-input-tokens': {what: 'Largest prompt this profile may send. Blank inherits the global input ceiling. Lower it for providers with a smaller input limit.'},
            'llm-max-output-tokens': {what: 'Largest reply this profile may request. Blank means no profile cap; each task still has its own safety ceiling.'},
            'llm-request-timeout': {what: 'How long to wait for a reply before treating the request as failed. Blank uses the app default. Raise it for slow models on long chunks.'},
            'llm-connect-timeout': {what: 'How long to wait to open a connection. Blank uses the request timeout.'},
            'llm-request-interval': {what: 'Minimum seconds between requests. Use it to stay under a provider rate limit; 0 sends as fast as replies arrive.'},
            'llm-api-retry-limit': {what: 'How many times a failed API call (connection error, rate limit, server error) is retried before giving up. Blank uses each stage’s default.'},
            'llm-on-api-exhaustion': {what: 'What happens when API retries run out: fail that chunk, or pause the run so you can fix the server and Resume from the same request.'},
            'llm-retry-initial-delay': {what: 'Wait before the first API retry, in seconds. Later retries multiply it by the backoff multiplier.'},
            'llm-retry-multiplier': {what: 'Each API retry waits this many times longer than the last.'},
            'llm-retry-max-delay': {what: 'Upper limit on the wait between API retries, in seconds.'},
            'llm-retry-jitter': {what: 'Randomises each retry wait by ± this fraction so parallel workers do not retry at the same moment.'},
            'llm-provider-headers': {what: 'Extra HTTP headers (a JSON object) sent with every request, for providers that need them. Leave empty otherwise.'},
            'llm-transport': {what: 'Send requests to the server above, or Manual: each request appears on the Script tab for you to answer elsewhere and paste back. The reply is checked exactly as a model’s would be.'},
            'llm-on-this-gpu': {what: 'Whether the LLM shares this machine’s GPU with audio generation. If not, script work can run while audio renders instead of waiting for the card. Auto treats a local address as yes and a remote one as no.'},
            'llm-reasoning-effort': {what: 'Sent as reasoning_effort on every request from this profile, for models that think before answering. Server default leaves it unset.', recommend: 'medium on a base model when time allows: minor-character attribution rose 57 → 63% at about 3× the time.', source: 'RECIPES.md → Prompt (reasoning on the base model)'},
            'llm-provider-extra-body': {what: 'Extra JSON fields merged into every request body, for provider-specific options. A sampling value the task sets (temperature, top_p, penalties) wins over this body; keys the task leaves unset fall back to it. Output-size fields here are still capped by the task limits.'},
            'llm-failover': {what: 'If this profile gives up (retries exhausted or a content-policy refusal), the rest of the run switches to the other profile. You are asked to confirm first when that would use a billed endpoint.'},
            'llm-ssh': {what: 'SSH host alias for the remote machine. Only the Optimize button uses it, to reconfigure a remote LM Studio.'},

            // Setup: TTS and rendering
            'tts-mode': {what: 'Local loads the built-in Qwen3-TTS model on this machine. External sends lines to a running Gradio TTS server. Apple MLX (experimental) runs Qwen3-TTS on Apple Silicon Macs in the separate mlx_env that Install creates; it supports custom, cloned, designed and LoRA voices (ensembles need Local).'},
            'tts-url': {what: 'Address of the external Qwen3-TTS Gradio server.'},
            'tts-external-urls': {what: 'Extra external TTS servers, one per line. Batch rendering spreads lines across them. Empty uses only the address above.'},
            'tts-external-timeout': {what: 'A line that takes longer than this on an external server is marked failed instead of waited on.'},
            'tts-external-server-number': {what: 'Select the saved external server to inspect, numbered from 1 in saved pool order. The check reads schema only; it does not save settings or generate audio.'},
            'tts-device': {what: 'Where the local TTS model runs. Auto picks the best available GPU, else the CPU.'},
            'tts-language': {what: 'Language the audio is spoken in. It does not change script generation; edit the prompts for that.'},
            'parallel-workers': {what: 'How many TTS requests run at once. More can be faster on a large GPU or server pool, but uses more memory.'},
            'batch-seed': {what: 'Seed for audio generation. A fixed number makes a re-render of the same line repeatable; blank or -1 is random.'},
            'compile-codec': {what: 'Compiles the audio codec with torch.compile.', recommend: 'Leave off: it currently has no effect on render speed.', source: '#1113 / #1120 measurement'},
            'batch-group-by-type': {what: 'Renders lines grouped by voice type for GPU efficiency, instead of in book order.'},
            'sub-batch-enabled': {what: 'Splits a batch by text length so short lines are not padded to the length of long ones.'},
            'tts-max-new-tokens': {what: 'Upper limit on audio generated per chunk. Too low cuts long lines short; lower values fit bigger batches.'},
            'sub-batch-min-size': {what: 'A batch is only split once it has at least this many chunks.'},
            'sub-batch-ratio': {what: 'A batch is split when its longest line is more than this many times its shortest.'},
            'sub-batch-max-items': {what: 'Hard cap on lines per sub-batch. 0 picks a size from the VRAM estimate.'},
            'pause-between-speakers': {what: 'Silence inserted when the speaker changes, in milliseconds, when audio is merged.'},
            'pause-same-speaker': {what: 'Silence inserted between consecutive lines by the same speaker, in milliseconds.'},
            "synthesis-windows-enabled": {what: "Use explicit limits to synthesize smaller windows inside a line. Save Configuration to apply these choices to future renders."},
            "synthesis-recovery-enabled": {what: "Keep verified windows for interrupted fixed-seed native local stock-voice renders on Linux. Off by default. Save Configuration to apply; unsupported renders continue normally and selected takes are preserved."},
            "synthesis-recovery-budget": {what: "Logical limit for indexed recovery audio across the workspace, in MiB (16–4096). Default 256. Interrupted cache writes remain charged; temporary working files are separate."},
            'speech-verification-enabled': {what: 'Check new English takes with cached CPU ASR and short-line acoustics. Off by default; save to apply. Confirmed missing or extra speech rejects the attempt and keeps the prior take. Unsupported or unavailable checks are labeled. Adds time and RAM; listening review is still needed.'},
            'speech-retry-enabled': {what: 'Off by default; save with speech checks enabled. Retry confirmed missing/extra speech once with a new seed. Unavailable or review keeps prior audio and never retries; with no prior take the line errors with no audio. Adds time; native batches run one line at a time. Not listening acceptance.'},
            "synthesis-sentence-gap": {what: "Optional target silence at sentence joins within one take. Blank preserves natural silence; trimming is limited by the edge trim setting."},
            "synthesis-clause-gap": {what: "Optional target silence at clause joins within one take. Blank preserves natural silence; trimming is limited by the edge trim setting."},
            "synthesis-paragraph-gap": {what: "Optional target silence at paragraph joins within one take. Blank preserves natural silence; trimming is limited by the edge trim setting."},
            "synthesis-edge-trim": {what: "Maximum detected quiet audio removed from each internal boundary edge. Zero preserves the original edges, and the outer line edges are always kept."},
            "synthesis-fade": {what: "Short fade at internal sentence, clause and paragraph boundaries. Zero disables fading. Listen to check consonants and endings after changing this value."},
            "synthesis-crossfade": {what: "Overlap adjacent continuation windows by up to this duration, bounded by available audio. Zero disables crossfading. Listen to check the resulting join."},
            "synthesis-quiet-threshold": {what: "Optional silence detection threshold from -120 to 0 dBFS. Blank uses the existing threshold. Quiet speech can require a lower value."},
            'reproducible-takes': {what: 'Regenerating an unchanged line gives the same take, and the Editor shows a Different take button for a new one. Covers one-at-a-time renders only; batch renders share one random state.'},
            'design-text-min-chars': {what: 'Shortest character line a persona voice is designed from. Very short lines like "Okay" make a voice hard to judge and a weak clone reference.'},
            'design-text-max-chars': {what: 'Longest character line a persona voice is designed from, up to 500. Longer lines are cut at a sentence end.'},

            // Setup: LLM generation settings
            'max-tokens': {what: 'Starting reply size for LLM requests. A verified larger context can raise it up to each task’s safety ceiling; a profile output ceiling caps it.'},
            'max-input-tokens': {what: 'Largest prompt any profile may send. Blank keeps the existing context checks. A profile’s own input ceiling overrides it.'},
            'temperature': {what: 'Sampling randomness for single-pass generation and review. 0 always picks the most likely token. The three-pass steps have their own temperatures below.'},
            'top-p': {what: 'Nucleus sampling: only tokens within this cumulative probability are considered.'},
            'top-k': {what: 'Only the K most likely tokens are considered. 0 disables it.'},
            'min-p': {what: 'Tokens less likely than this fraction of the top token are dropped. 0 disables it.'},
            'presence-penalty': {what: 'Discourages repeating tokens that already appeared. 0 disables it.'},
            'banned-tokens': {what: 'Comma-separated tokens the model may not produce. To turn reasoning off, use Reasoning effort rather than banning the think tag.'},
            'merge-narrators': {what: 'During review, joins neighbouring NARRATOR lines that share a delivery note into one longer line. Leave off for finer per-line voice control.'},
            'review-target-chars': {what: 'Size review requests by characters instead of entry count, counting only entry text. 0 keeps the current 25-entry batching. The model rewrites every entry you send it, so its reply grows with this value; if the reply exceeds Max tokens, that batch fails and keeps its original text.'},

            // Setup: three-pass annotation
            'tp-chunk-size': {what: 'How much book text Step 1 sends per request when splitting it into lines. Bigger pieces mean fewer requests, but a longer reply that is redone whole if one word comes back wrong.'},
            'tp-attribute-batch-size': {what: 'How many lines Step 2 sends together when deciding who speaks.', recommend: '25, the size every attribution measurement used.', source: 'RECIPES.md → Prompt (product batch 25)'},
            'tp-attribute-context-chars': {what: 'Extra book text shown before and after each Step 2 request, as evidence only. Each 1,000 characters adds about 300 tokens per request.'},
            'tp-instruct-context-chars': {what: 'Extra book text shown around each Step 3 (delivery notes) request.', recommend: '0. In a blind review the default never lost to the old behaviour, and no non-zero value was better.', source: '#1109 evaluation'},
            'tp-attribute-target-chars': {what: 'Size Step 2 requests by characters instead of line count. 0 keeps line-based batching.'},
            'tp-instruct-target-chars': {what: 'Size Step 3 requests by characters instead of line count. 0 keeps line-based batching.'},
            'tp-segment-output-ratio': {what: 'Step 1’s reply budget as a multiple of the text sent. Raise it for models that write a lot of formatting around the text.'},
            'tp-segmentation': {what: 'How Step 1 finds the dialogue: from quote marks, from the model, or both.', recommend: 'Quote marks first, model for the rest. Every three-pass result was measured with it, and books with em-dash or unmarked dialogue need it.', source: 'RECIPES.md → Pass 1: dialogue detection'},
            'tp-pass1-format': {what: 'For chunks the quote marks don’t settle: rewrite the text (Full) or label numbered sentences (Compact, experimental, which falls back to Full on any unusable reply).', recommend: 'Full text. Compact used fewer tokens but scored a little lower on clean books.', source: '#744 / #1123'},
            'tp-bracket-model-system': {what: 'A SYSTEM label overrides the bracket choice for that line. Choose its voice in Voices.', recommend: 'Leave this off unless the book mixes speech and system messages. Turning it on can increase model costs. Start a new run to change this setting.', source: '#3130'},
            'tp-bracket-roles': {what: 'For a paragraph that is only a bracketed line ([…], <…>, 《…》, 【…】): read it as narration, as speech with a speaker from Step 2, or with the SYSTEM voice.', recommend: 'Narration. Change a shape only for a book that uses it for one thing, for example dialogue in a fan translation, or game windows in a LitRPG book. Each book keeps its own choice; a new book starts at Narration.', source: '#2808'},
            'tp-delivery-direction': {what: 'For the Step 3 notes: keep today’s notes (Current) or ask the model to also say how each line answers the one before it and to mark pauses (a beat, a cut-off, trailing off) that become silence between lines. The experimental modes are being evaluated in a blind listening test and are off by default.', recommend: 'Current notes. The experimental modes need the default Step 3 prompt preset, and changing this restarts an unfinished book instead of resuming it.', source: '#1258'},
            'tp-quoted-must-be-spoken': {what: 'Rejects a Step 1 reply that types quoted text as narration.'},
            'tp-unquoted-must-be-narrator': {what: 'Rejects a Step 1 reply that types unquoted text as speech.'},
            'tp-keep-whole-batch': {what: 'Keeps a Step 2 batch whose only problems are names written in lower case in the book or an unnamed quoted line. Those lines are marked for review instead of re-asked.'},
            'cast-list-incremental': {what: 'Experimental sequential cast discovery with the complete accumulated roster and aliases. Also adds explicit cast alias evidence to Step 2. On by default; save configuration before building or generating.', source: '#1931'},
            'cast-list-source-chars': {what: 'Maximum source characters per experimental window, including separators. Whole paragraphs only; wrapped lines stay intact. If one cannot fit, raise the cap or add blank lines (changes source identity). Instructions and roster also need context. Failure preserves the previous cast.'},
            'cast-list-max-tokens': {what: 'Requested reply tokens per cast window, or for the legacy whole-book request. Profile limits still apply; truncated replies are discarded.'},
            'tp-group-rule': {what: 'Unnamed dialogue from a group on the cast list (e.g. THE GUARDS) is assigned to that group instead of UNKNOWN.'},
            'tp-speaker-traits': {what: 'Also records gender, age group and ageless status for each line. This adds to every Step 2 reply; check the inferred traits against the book.'},
            'tp-segment-temperature': {what: 'Sampling randomness for Step 1 (splitting text into lines).'},
            'tp-attribute-temperature': {what: 'Sampling randomness for Step 2 (who speaks).'},
            'tp-instruct-temperature': {what: 'Sampling randomness for Step 3 (delivery notes).'},
            'context-rescue-windows': {what: 'When a line can’t be attributed from its chunk, it is retried with this much surrounding text (characters), smallest first.'},
            'context-rescue-retries': {what: 'Attempts per context-rescue window before moving to the next, larger one.'},
            'lmstudio-optimize-toggle': {what: 'Reloads LM Studio with tuned settings: locally context 8192 and parallel 1 (kept low for VRAM safety); remotely context 98304 and parallel 2 over SSH. Off restores LM Studio’s defaults.'},

            // Setup: prompts
            'prompt-preset-select': {what: 'How Step 2 asks the model who speaks each line. michel2_full is the default. michel2_spoken labels only the quotes and fills narration in code. If you serve an attribution adapter, keep the prompt it was trained on (usually michel2_full). Check confirms served path and positive scale only.', recommend: 'michel2_spoken on Qwen3-14B without an adapter: +6.5 points on a local gold set (p = 0.001) with about 3× less Step 2 time. Not yet measured on other models.', source: '#1171 / #1176 A/Bs'},
            'cast-prompt-preset-select': {what: 'Saved instructions for building the cast list. Each preset includes whole-book and experimental incremental instructions. Save Setup before starting a build.'},
            'cast-whole-book-prompt': {what: 'Literal instructions for whole-book cast discovery. The builder appends the prepared source. Keep the JSON array of name and aliases objects.'},
            'cast-incremental-prompt': {what: 'Literal instructions used only with experimental incremental discovery. Every window still receives all validated names and aliases; source coverage and merge validation remain enforced.'},
            'pass1-prompt-preset-select': {what: 'Prompt preset for Step 1 (splitting text into lines). Default uses the checked-in prompt.'},
            'pass1_compact-system-prompt': {"what":"Compact labels (experimental). These system instructions apply only to this experimental prompt family."},
            'pass1_compact-user-prompt': {"what":"Used only when Compact labels is selected for Pass 1. Save Setup before generating. Keep one {units} placeholder and the numbered JSON label response. Quote parsing and ordinary fallback still apply."},
            'pass1_compact-prompt-preset-select': {"what":"Choose a saved preset for compact labels (experimental). Changing this preset does not enable the experiment. Save Setup to use it for future requests."},
            'pass3_gaps-system-prompt': {"what":"Notes with timed pauses (experimental). These system instructions apply only to this experimental prompt family."},
            'pass3_gaps-user-prompt': {"what":"Used only for Current notes + timed pauses. Save Setup before generating. Keep one {batch} placeholder and the n, instruct and gap response fields. Use the default ordinary Step 3 preset."},
            'pass3_gaps-prompt-preset-select': {"what":"Choose a saved preset for notes with timed pauses (experimental). Changing this preset does not enable the experiment. Save Setup to use it for future requests."},
            'pass3_directed-system-prompt': {"what":"Directed replies and intent only (experimental). These system instructions apply only to this experimental prompt family."},
            'pass3_directed-user-prompt': {"what":"Shared by Directed replies + timed pauses and Intent only + timed pauses. Save Setup before generating. Keep one {batch} placeholder and the n, answers, action, delivery and gap response fields. Intent only omits delivery when composing notes. Use the default ordinary Step 3 preset."},
            'pass3_directed-prompt-preset-select': {"what":"Choose a saved preset for directed replies and intent only (experimental). Changing this preset does not enable the experiment. Save Setup to use it for future requests."},
            'pass1-system-prompt': {what: 'Step 1 system prompt. Edit only to customise; the text must still come back word for word.'},
            'pass1-user-prompt': {what: 'Step 1 user prompt template. It must keep {chunk}.'},
            'system-prompt': {what: 'Attribution instruction block. Default-shaped prompts must keep {roster} and {batch}; passage-shaped prompts (michel, michel2…) get the roster and marked passage added around them.'},
            'user-prompt': {what: 'Attribution user instruction. The pipeline fills {roster} and {batch}.'},
            'prompt-example': {what: 'Worked example shown to the model before the roster. Used by the michel2_shot preset.'},
            'pass3-prompt-preset-select': {what: 'Prompt preset for Step 3 (delivery notes). Default uses the checked-in prompt.'},
            'pass3-system-prompt': {what: 'Step 3 system prompt for writing delivery notes.'},
            'pass3-user-prompt': {what: 'Step 3 user prompt template. It must keep {batch}.'},
            'review-prompt-preset-select': {what: 'Saved review prompts. Default uses the checked-in prompts; a custom user template must keep {context} and {batch}. Labels-only review ignores these prompts. Switching presets changes the prompts saved in Setup, so an already-reviewed book is reviewed again.'},
            'review-system-prompt': {what: 'Instructions for the review pass: which mistakes to fix and how.'},
            'review-user-prompt': {what: 'Template for each review batch. It must keep {context} and {batch}.'},
            'review-labels-only': {what: "Only correct each line's speaker and delivery labels; the script text is never rewritten, and a custom Review System or User prompt is ignored in favour of its own label prompt. Part of a completed review's identity, so changing it reviews the book again."},
            'persona-prompt-preset-select': {what: 'Saved persona prompts. Default uses the checked-in prompts. A custom user template needs {sample_lines}, {narrator_context} or {ref_candidates}, or the model gets no text about the character.'},
            'persona-system-prompt': {what: 'System instruction for voice-persona generation, shared by basic and advanced modes.'},
            'persona-user-prompt': {what: 'Template for a basic persona. It uses {speaker}, {narrator_context}, {sample_lines} and {ref_candidates}.'},
            'persona-reference-chars': {what: 'How much character evidence the advanced persona compilation may send per request. The model’s context may force smaller requests.'},
            'persona-unknown-network-context': {what: 'Use the allowance above for network models whose context size is unknown. Turn on only if the provider supports large requests; rejections fall back to smaller batches.'},
            'voice_design-prompt-preset-select': {what: 'Saved Voice Design prompts for advanced personas. Default uses the checked-in prompts. A custom compilation prompt must keep {character_ref}.'},
            'voice_design-system-prompt': {what: 'Rules the model follows when advanced mode writes the final voice description. They are added after the Persona System Prompt. Blank uses the checked-in text.'},
            'persona-advanced-prompt': {what: 'Template for the advanced persona compilation. It uses {character_ref}.'},

            // Script tab
            'source-scope-search': {what: 'Find a saved entry by its heading or words. Search does not change the book.'},
            'source-scope-entry': {what: 'Choose the first saved entry to retain. Preview checks the exact source words, chunk boundary, voices and saved audio before any change.'},
            'script-batch-mode': {what: 'Generate scripts for several books in one run instead of one.'},
            'file-upload': {what: 'Text, Markdown, EPUB or DOCX policy v2: body paragraphs, known metadata and checked style inheritance. DOCX requires preview and Accept; original, text and receipt are retained. Unsupported structures refuse. No inference starts. Inspect retained DOCX files for metadata and offline cleanup guidance.'},
            'epub-extraction-report-enabled': {what: 'Include a page-local EPUB import snapshot of source hashes, reading order and extraction decisions. It does not change speech text. Paths and chapter labels may be private; incomplete detail is marked. Re-upload to inspect another source revision.'},
            'existing-upload-select': {what: 'Reuse a book uploaded earlier instead of uploading it again.'},
            'script-first-person-narrator': {what: 'For books narrated in the first person: the narrator’s exact character name, so their narration and dialogue get one voice. Leave empty otherwise.'},
            'script-batch-files': {what: 'The books for a multi-book run: text, Markdown or EPUB. DOCX batch import is unsupported; preview and accept DOCX individually first.'},
            'script-collision-policy': {what: 'What a multi-book run does when a book already has a saved script: skip it, save a new version, or back up and replace it.'},
            'script-batch-build-cast-lists': {what: 'Builds a cast list for each book that has none first, with extra requests for each book, so unnamed speakers get their own label instead of UNKNOWN.', recommend: 'On: in an A/B on 5 PDNC books, unnamed speakers went from 0% to 72% correct and named speakers from 69% to 93%.', source: '#653 / #728 cast-list A/B'},
            'review-batch-mode': {what: 'Review several saved books in one run instead of the current one.'},
            'review-dedupe-speakers': {what: 'Merges different names for the same character (e.g. a first name and a full name) into one speaker and voice.'},
            'script-strip-front-matter': {what: 'Removes known non-story boilerplate (translator’s notes, tables of contents) before the text is sent to the LLM.'},
            'script-literal-source-preserving': {what: 'Keeps the book’s exact words through annotation and review. Numbers and symbols may still be expanded later for speech.'},
            'review-force-rerun': {what: 'Review again even if nothing changed since the last completed review.'},
            'review-context-window': {what: 'Extra entries sent on each side of every reviewed entry, counted in whole entries (1–100, default 4) or characters of their text (up to 1,000,000). Entries are never split; in Characters mode one neighbour longer than the limit is still sent on its own. More context is slower and costs more.'},
            'review-batch-find-nicknames': {what: 'Before merging names, discovers each book’s nicknames and shares them across the series.'},
            'review-batch-bidirectional': {what: 'Runs nickname discovery forward and then backward, so early books pick up names that are explained later. Needs nickname discovery; about twice the time.'},
            'review-batch-context-window': {what: '0 runs the standard review. Above 0, each line is reviewed with that many neighbouring lines on each side (1–100 entries).'},
            'speaker-review-source': {what: 'Which speaker labels to check: the current script or an attribution checkpoint.'},
            'speaker-review-reference': {what: 'A saved script to compare the labels against, used as a provisional reference.'},
            'speaker-review-max-pairs': {what: 'Most label pairs sent for review in one run (up to 20).'},
            'speaker-review-partial': {what: 'Allow reviewing labels from an attribution checkpoint that has not finished.'},
            'speaker-review-consent': {what: 'Confirms that the shown book and reference excerpts may be sent to this model endpoint. Remote providers may charge for it.'},
            'save-script-name': {what: 'Name to save the current script under in the script library.'},
            'source-preview-confirm': {what: 'Confirms the loaded source-text excerpt snapshot for the current book in this tab. Reload the preview to check the current source.'},
            'single-voice-source': {what: 'Speaker whose existing voice to review for book-wide use. Preview lists every affected speaker before anything is applied.'},

            // Voices tab
            'voices-show-reviews': {what: 'Show or hide the persona and voice review buttons on every voice card. This display preference is saved in this browser when storage is available; it does not change saved review statuses.'},
            'voices-state-filter': {what: 'Show all characters, or only those with or without state cards (per-state voices, e.g. a time skip).'},
            'voices-hide-ready': {what: 'Hide characters already marked ready.'},
            'narrator-strategy': {what: 'How the narrator voice is chosen: one global voice, or varied by scene focus, chapter, focus character, or the character’s gender and age.'},
            'narrator-focus': {what: 'Character whose narrator variant is previewed.'},
            'narrator-version': {what: 'Narrator voice version to preview.'},
            'voices-scope': {what: 'Assign voices only to characters that have none, or to every character (replacing current voices).'},
            'voices-keep-in-library': {what: 'Save the current voices to the library before they are replaced.'},
            'advanced-persona-toggle': {what: 'Advanced persona mode: gathers evidence about each character across the whole script before writing the persona, instead of one sample.'},
            'persona-batch-size': {what: 'Script lines per persona-evidence request in advanced mode.'},
            'persona-context-lines': {what: 'Number of sample spoken lines per character included in the persona prompt.'},
            'persona-context-custom': {what: 'Custom number of sample spoken lines per character included in the persona prompt.'},
            'persona-recovery-speaker': {what: 'The character whose persona you are recovering by hand.'},
            'persona-recovery-json': {what: 'The persona JSON reply you got from another LLM, pasted here to validate and save.'},
            'persona-recovery-state': {what: 'Save the recovered persona for the base character or one of its states.'},
            'persona-recovery-samples': {what: 'Dialogue samples included when you copy the persona prompt.'},
            'persona-recovery-narration': {what: 'Narration context included when you copy the persona prompt.'},
            'cast-select': {what: 'The saved cast (character → voice mapping) applied to this book.'},

            // Editor tab
            'sound-assets-file': {what: 'Choose WAV, FLAC, MP3 or OGG audio to retain in the sound asset library. Import verifies the complete file. It does not change book audio; use the library to audition it first.'},
            'editor-repair-chapter': {what: 'Choose one detected export chapter, or the entire book, for the audio repair preview. Without headings, the whole script is one chapter.'},
            'editor-chapter-selection': {what: 'Chapter numbers to render, as in the Result tab’s chapter box: single numbers and ranges separated by commas, for example 1-3, 5.'},
            'editor-chapter-regenerate': {what: 'Also replace audio for lines in these chapters that already have it. Off by default, so only missing lines are rendered. Asks before replacing.'},
            'editor-repair-speakers': {what: 'Select one or more literal speaker labels to include in the repair preview. Preview shows the exact affected lines before audio replacement.'},
            'editor-quality-filter': {what: 'Filter the take review queue by saved findings, historical speech evidence or missing checks. Compare retained candidates without changing audio; restoration requires an explicit action. Unknown evidence is not a clean result.'},
            'chk-drift-only': {what: 'Show only chunks the drift check flagged as sounding unlike their speaker’s reference voice.'},

            // Manual Audiobookshelf delivery
            'abs-server-url': {what: 'Audiobookshelf server address. Use HTTPS, or HTTP for localhost only. Saving selects the server; it does not upload audio.'},
            'abs-api-key': {what: 'API key for this Audiobookshelf server. Saved in the OS credential store and never returned to the page. Leave blank to keep the stored key.'},
            'abs-export-format': {what: 'Choose a completed, current MP3 or M4B export to deliver. The preview checks its saved identity before sending.'},
            'abs-title': {what: 'Title to send with the audiobook. Changing it clears the delivery preview.'},
            'abs-library': {what: 'Destination library returned by Load libraries. Loading libraries contacts the selected server without uploading audio.'},
            'abs-folder': {what: 'Destination folder within the selected library. Preview checks that the folder belongs to that library.'},
            'abs-author': {what: 'Optional author metadata sent with the audiobook. Leave blank to omit it.'},
            'abs-series': {what: 'Optional series metadata sent with the audiobook. Leave blank to omit it.'},
            'abs-right-to-share': {what: 'Confirm that you have permission to share the current export and its voices. Confirmation enables Send only after a current preview.'},
            // Optional OPDS catalog
            'calibre-root-url': {what: 'Catalog root URL to browse. It is used only after you save the catalog settings; browsing does not save it.'},
            'calibre-username': {what: 'Optional catalog username. Saving stores it with the root URL; browsing contacts the saved catalog only.'},
            'calibre-password': {what: 'Catalog password. Blank keeps the stored password. It is never shown again after saving.'},
            'calibre-clear-password': {what: 'Clear the stored catalog password when you next save. Use with Load saved settings review before saving again.'},
            // Result tab
            'export-quality-noise': {what: 'Level below which every audio channel counts as silent during the next MP3, M4B or chapter check. Authored pauses are excluded; Audacity checks track structure instead.'},
            'export-quality-gap': {what: 'Minimum unexpected silent interval reported during the next assembled export, in seconds. It warns by default; enable rejection to refuse these gaps before replacing a delivery.'},
            'export-quality-reject': {what: 'Refuse the next MP3, M4B or chapter export if an unexpected long silent interval is detected. Leave unchecked for advisory results. Failed attempts preserve earlier deliveries.'},
            'levelNarrator': {what: 'Level each narrator clip toward the median narrator loudness before assembling the next export. Does not alter source clips or start a job.'},
            'export-mastering-enabled': {what: 'Opt in to measured loudness and true-peak processing for the next assembled export. Does not alter source clips or start a job.'},
            'export-mastering-loudness': {what: 'Target integrated loudness, from -24 to -14 LUFS. Check the measured final file; a target alone does not establish compliance.'},
            'export-mastering-peak': {what: 'Target true-peak ceiling, from -9 to -1 dBTP. Lossy encoding may change the achieved peak; compare final measurements.'},
            'pronunciation-line': {what: 'Choose a current script line whose assigned voice, narrator context and voice timeline will be used for disposable pronunciation auditions.'},
            'pronunciation-audition-original': {what: 'Short original spelling to audition literally, without applying saved pronunciation substitutions. Generates temporary audio only.'},
            'pronunciation-audition-spoken': {what: 'Short proposed spoken replacement, applied to the original spelling through normal speech preparation with the selected line voice. Listening decides whether the replacement helps.'},
            'date-order-choice': {what: 'How this book reads slash dates that fit both orders, such as 1/2/1900: month first (US) or day first (UK). Auto follows the book\'s own unambiguous dates, then its spelling, and leaves the date as written when neither decides. Applies to lines rendered from now on; audio already rendered is kept.'},
            'm4b-title': {what: 'Book title written into the M4B metadata. An untouched blank uses Audiobook; clearing an entered title or choosing Leave empty omits it.'},
            'm4b-author': {what: 'Author written into the M4B metadata.'},
            'm4b-narrator': {what: 'Narrator credit written into the M4B metadata.'},
            'm4b-year': {what: 'Year written into the M4B metadata.'},
            'm4b-description': {what: 'Short description written into the M4B metadata.'},
            'm4b-cover-input': {what: 'Cover image embedded in the M4B.'},
            'm4b-publication-origin': {what: 'Choose an exact captured EPUB origin. Identical extracted text can have different publication metadata.'},
            'm4b-publication-title-choice': {what: 'Choose a title suggestion for an untouched blank Title field. Entered or intentionally cleared titles are kept.'},
            'm4b-publication-author-choice': {what: 'Choose an author suggestion for an untouched blank Author field. Entered or intentionally cleared authors are kept.'},
            'm4b-publication-cover-choice': {what: 'Select the captured cover for export without replacing an uploaded cover asset.'},
            'm4b-publication-reviewed': {what: 'Confirm you reviewed the origin and stale or ambiguous details. Source capture does not certify script wording.'},
            'm4b-per-chunk': {what: 'One M4B chapter per chunk instead of grouping by detected chapter headings.'},
            'm4b-require-ready': {what: 'Refuse to export until every speaker is marked ready.'},
            'chapter-template': {what: 'Filename pattern for chapter files. Fields: {chapter_number} {chapter_name} {book_name} {series_name} {volume_number}. The extension is added for you.'},
            'chapter-template-preset': {what: 'Saved filename patterns. Pick one to fill the template.'},
            'chapter-padding': {what: 'Zero-padding for chapter numbers in filenames (1, 01 or 001).'},
            'chapter-format': {what: 'Audio format of the chapter files.'},
            'chapter-book-name': {what: 'Value used for {book_name} in filenames.'},
            'chapter-series-name': {what: 'Value used for {series_name} in filenames.'},
            'chapter-volume': {what: 'Value used for {volume_number} in filenames.'},
            'chapter-selection': {what: 'Export only these chapters, e.g. 1, 3, 5-7. Empty exports all.'},
            'chapter-per-chunk': {what: 'Use the same chapter detection as the M4B export (one chapter per chunk).'},
            'chapter-changed-only': {what: 'Export only chapters whose audio changed since their last export. Turn off for a complete set.'},
            'chapter-require-ready': {what: 'Refuse to export until every speaker is marked ready.'},
            'readalong-include-text': {what: 'Include the script text in the downloadable sidecar. Unchecked sidecars contain timings only.'},
            'readaloud-timing-mode': {what: 'Choose EPUB timing. Auto uses Qwen3 when its isolated runtime and model are ready; otherwise it uses CPU chunk timing. Qwen estimates sentence times. Chunk uses editor chunk bounds and needs no extra model. See docs/readalong.md for installation.'},
            'readaloud-timing-device': {what: 'Choose where Qwen alignment runs. Auto uses an eligible GPU or CPU. A GPU build reserves the shared GPU lock; wait for other GPU work to finish. Chunk timing always uses CPU.'},
            'readaloud-timing-language': {what: 'Speech language for Qwen alignment. EPUB language reads the retained book metadata. Choose an override when metadata is wrong or unavailable; unsupported languages are refused. Chunk timing has no aligner-language limit.'},

            // Advanced tabs and shared dialogs
            'manual-llm-reply': {what: 'Paste only the answer to the current manual request. Submit checks it against that request before the waiting task continues.'},
            'design-description': {what: 'Describe the voice to create, such as its tone, accent and delivery. Generate a new preview after changing this description.'},
            'design-sample-text': {what: 'The words spoken in the designed-voice preview. Changing this text requires a new preview before saving.'},
            'casting-search': {what: 'Search every designed voice. Words match the name, description and sample line; field:value narrows by book, gender, age, tone, texture, status, priority, tag, source or name, and a leading - excludes.'},
            'casting-book': {what: 'Show only voices designed for one book. Saved Designer voices are listed under Designer.'},
            'casting-gender': {what: 'Show only voices whose description reads as this gender. Tags come from keywords in the description, not from the audio.'},
            'casting-age': {what: 'Show only voices whose description mentions this age group. A voice can carry more than one age group.'},
            'casting-status': {what: 'Show only voices with this review status: Unreviewed, Shortlist, Callback or Reject.'},
            'casting-sort': {what: 'Order the casting results by name, book, review status or priority.'},
            'casting-health': {what: 'Filter missing audio, descriptions, sample lines, duplicate normalized names or skipped folders. Counts cover the whole catalogue. Same-name variants need not be the same speaker.'},
            'casting-collection': {what: 'Collections are existing voice-library casts. Add catalogue clones with a member name, then review mappings before applying to the active book. Existing names are never silently replaced.'},
            'casting-collection-name': {what: 'Name a new voice-library cast to use as a collection. Choose it, then add catalogue voices from their cards.'},
            'casting-review-notes': {what: 'Notes for the voice being reviewed, such as pronunciation or which character it could suit. Save notes keeps them with the voice.'},
            'design-voice-name': {what: 'Name used to save this designed voice so it can be selected again.'},
            'design-alias-select': {what: 'Link this voice to an existing character alias when saving it. None leaves it without an alias link.'},
            'prep-batch-mode': {what: 'Prepare several audio files as separate training datasets. All settings on this page apply to every file, except the source text and the output filename.'},
            'prep-audio-file': {what: 'WAV or MP3 recording to transcribe and split into a voice-training dataset.'},
            'prep-model': {what: 'GGUF model file that annotates the text during preparation. Enter its path. A start without it is refused.'},
            'prep-fallback-model': {what: 'Optional fallback GGUF model path for annotation during preparation.'},
            'prep-source-file': {what: 'Optional EPUB or text file matching the recording, used for source-guided chunking and alignment recovery.'},
            'prep-source-threshold': {what: 'Minimum source-match ratio from 0 to 1. Matching chunks use source spelling; lower-scoring chunks are dropped unless Keep unaligned chunks is enabled.'},
            'prep-keep-unaligned': {what: 'Keep chunks that fail source matching instead of dropping them. Their text may need inspection before training.'},
            'prep-source-start': {what: 'Word position in the source text where alignment should begin.'},
            'prep-source-start-text': {what: 'Find this text in the source and use it as the alignment starting point.'},
            'prep-no-auto-anchor': {what: 'Disable automatic selection of a starting anchor in the source text.'},
            'prep-chunk-size': {what: 'Target duration in seconds for audio chunks produced during preparation.'},
            'prep-min-chunk-duration': {what: 'Shortest audio chunk to keep, in seconds. Shorter chunks are discarded.'},
            'prep-batch-size': {what: 'Number of chunks grouped into an LLM annotation batch.'},
            'prep-resume': {what: 'Go on with this book\'s unfinished work, and stop if there is none. Without this option, the run also goes on with unfinished work that it finds, and starts from scratch only if there is none. In batch mode, a book without unfinished work starts from scratch.'},
            'prep-force': {what: 'Delete this book\'s unfinished work and start from scratch. The work of other books stays. Do not use it together with the resume option. In batch mode, this applies to every book in the list.'},
            'prep-enrich-with-llm': {what: 'Run the optional LLM enrichment stage and show its speaker, narration-style and emotion settings.'},
            'prep-allow-cpu-fallback': {what: 'Permit enrichment on the CPU when GPU support is unavailable. CPU enrichment can take substantially longer.'},
            'prep-llm-model-path': {what: 'GGUF model path for the optional enrichment stage.'},
            'prep-enrich-speaker': {what: 'Include speaker-attribution information in LLM enrichment.'},
            'prep-enrich-narration': {what: 'Include narration-style descriptions in LLM enrichment.'},
            'prep-enrich-emotion': {what: 'Include emotional-tone descriptions in LLM enrichment.'},
            'prep-batch-files': {what: 'Choose the recordings to prepare as separate datasets in batch mode.'},
            'prep-output': {what: 'Filename of the training-dataset ZIP produced by single-file preparation.'},
            'prep-lang': {what: 'Language of the recording being prepared for training.'},
            'prep-confidence': {what: 'Minimum average word-alignment confidence from 0 to 1 for keeping a chunk. Higher values reject more chunks.'},
            'prep-snr': {what: 'Minimum signal-to-noise ratio in decibels for keeping a chunk. Higher values reject noisier audio.'},
            'prep-diarization-mode': {what: 'Off skips speaker separation. Auto checks for multiple speakers; Always diarize runs speaker separation regardless.'},
            'prep-hf-token': {what: 'Hugging Face token with access to the diarization model. It is used for this run and is not saved.'},
            'vl-rocm_python': {what: 'Python interpreter used by the Voice Lab pipeline. It needs the dependencies required by the selected stages.'},
            'vl-profiler_model': {what: 'Optional GGUF model used to write voice profiles. Blank uses the profiler default.'},
            'vl-zips_dir_cfg': {what: 'Default dataset input folder saved in the Voice Lab pipeline settings.'},
            'vl-epub_dirs': {what: 'Folders searched for EPUB prose context when generating voice descriptions. Enter one folder per line.'},
            'vl-zips_dir': {what: 'Dataset input folder for this pipeline run, containing narrator subfolders.'},
            'vl-stage-quality': {what: 'Audit clip health and duplicate evidence. This stage reports warnings rather than silently removing clips.'},
            'vl-stage-dedup': {what: 'Cluster voices, merge confirmed matches and remove exact duplicate clips before training.'},
            'vl-stage-train': {what: 'Train a LoRA adapter for each deduplicated voice dataset.'},
            'vl-stage-evaluate': {what: 'Generate fixed evaluation probes and report speaker-similarity, silence and clipping warnings.'},
            'vl-stage-profile': {what: 'Build acoustic and LLM descriptions of the voices.'},
            'vl-stage-name': {what: 'Create descriptive voice names and, when enabled below, rename the adapters.'},
            'vl-language': {what: 'Used only for datasets whose language is not known, for example an older dataset with little text. Every other dataset keeps the language shown under Language of each dataset. To change one dataset, choose its language there.'},
            'vl-device': {what: 'Device requested for pipeline model work: automatic selection, CUDA or CPU.'},
            'vl-target-loss': {what: 'Stop training early when average training loss reaches this target or lower. Loss alone does not establish voice quality.'},
            'vl-max-epochs': {what: 'Maximum number of passes through each voice dataset before training stops.'},
            'vl-lora-r': {what: 'Rank of the adapter trained by Voice Lab, controlling its capacity and memory requirements.'},
            'vl-candidate-checkpoints': {what: 'Number of retained checkpoint candidates requested for evaluation, up to two. Zero requests no candidate checkpoints.'},
            'vl-name-apply': {what: 'Allow the naming stage to rename adapters. Unchecked produces a dry-run preview.'},
            'vl-name-overwrite': {what: 'Allow the naming stage to replace descriptive names that adapters already have.'},
            'lora-dataset-file': {what: 'Training-dataset ZIP to upload. Upload it before selecting it for training.'},
            'lora-adapter-name': {what: 'Name of the LoRA adapter created by this training run.'},
            'lora-dataset-select': {what: 'Uploaded dataset whose audio and transcripts will be used to train this adapter.'},
            'lora-epochs': {what: 'Number of full passes through the selected training dataset.'},
            'lora-lr': {what: 'Learning rate: the size of each training weight update.'},
            'lora-batch-size': {what: 'Number of training samples processed together in a step. Larger batches require more memory.'},
            'lora-rank': {what: 'Capacity of the LoRA adapter. It also affects adapter size and training memory use.'},
            'lora-alpha': {what: 'Scaling factor applied to LoRA updates relative to the adapter rank.'},
            'lora-grad-accum': {what: 'Number of steps whose gradients are accumulated before a weight update. Effective batch size is batch size multiplied by this value.'},
            'lora-language': {what: 'Language the voice is trained in. From the dataset uses the language shown below the list; choose another one only if that is wrong. Auto leaves out the language token and is meant for a language that is not in the list.'},
            'lora-test-adapter': {what: 'Trained adapter to use when generating test audio.'},
            'lora-test-text': {what: 'Words to synthesize for the selected adapter test.'},
            'lora-test-instruct': {what: 'Optional delivery instruction for test audio, such as warm or gentle narration.'},
            'dsb-project-select': {what: 'Saved dataset-building project to open, including its sample rows and generated audio.'},
            'dsb-description': {what: 'Voice description used to synthesize this dataset project’s samples.'},
            'dsb-global-seed': {what: 'Project seed used for dataset generation. Blank or -1 lets the server select a seed; a sample seed of 0 or higher overrides it.'},
            'dsb-ref-select': {what: 'Generated sample selected as the dataset project’s reference clip.'},
            'benchmark-manifest': {what: 'JSON object defining benchmark stage, targets, fixtures and settings. It must pass Preflight before Start is enabled.'},
            'clone-import-ref-text': {what: 'Exact transcript of the reference recording, including punctuation. It is required for importing the clip.'},
            'clone-import-source-title': {what: 'Optional title or description documenting where the reference recording came from.'},
            'clone-import-source-url': {what: 'Optional source link recorded with this reference clip.'},
            'clone-import-rights-basis': {what: 'Optional record of why you may use this recording, such as your own recording, a licence or permission.'},
            'clone-import-rights-confirmed': {what: 'Confirm that you have permission to use the recording. Import also requires its exact transcript.'},
            'clone-cleanup-gain': {what: 'Full-length amplitude multiplier from 0.25 to 4.0; 1.0 leaves gain unchanged. It does not trim the reference. A candidate that would clip is refused.'},
            'clone-cleanup-remove-dc': {what: 'Optionally remove the constant DC offset before applying gain. This changes the full-length waveform; it does not certify speaker identity, words or quality.'},
            'clone-cleanup-listened-original': {what: 'Confirm that you listened to the labelled Original reference. This is your listening confirmation, not automated transcript, speaker or quality verification.'},
            'clone-cleanup-listened-candidate': {what: 'Confirm that you listened to the labelled Candidate and compared it with the Original. This is your listening confirmation, not automated transcript, speaker or quality verification.'},
            'manual-copy-text': {what: 'Read-only text for manual copying when the browser refuses automatic clipboard access.'},
            'preset-editor-name': {what: 'Name of the preset to save. An existing name replaces that saved preset.'},
            'preset-editor-description': {what: 'Optional note describing when to use this preset.'},
        };

        const ACTION_HELP = {
            'openScriptWorkspace': 'Open Script to choose a source or review its publication status. No generation starts.',
            'openUnsupportedPythonNotice': 'Open the notice about the old Python version. Your installed Alexandria keeps working after that day. Only a later update may need a newer Python.',
            'editorWaveformSeek': 'Seek within the selected saved take by clicking or dragging. Left/Right moves five seconds; Home/End moves to the boundaries. This does not regenerate audio.',
            'openBasicWorkflowControl': 'Open the existing Voices or Result controls. This does not copy settings, save changes or start generation.',
            'refreshScriptIngestFacts': 'Read the active source, validated roster and script comparison again. Unknown or stale evidence stays unverified; this starts no model task.',
            'troubleshootLlmConnection': 'Show endpoint troubleshooting beside the connection result. No request is sent and no settings are saved.',
            'editorToolSoundAssets': 'Show the sound library: import, audition and delete reusable effects. Opening the panel changes nothing.',
            'editorToolSoundCues': 'Show where effects are cued against script lines. Opening the panel changes no cue.',
            'editorToolRenditions': 'Show recorded renditions and stems. Opening the panel renders nothing.',
            'editorToolMixes': 'Show the mixed audio review and its exports. Opening the panel mixes nothing.',
            'editorToolPronunciation': 'Show pronunciation rules and the preview that applies them. Opening the panel changes no rule.',
            'editorToolChapters': 'Show chapter-by-chapter script generation. Opening the panel starts nothing.',
            'editorToolRepair': 'Show the repair panel for regenerating only the audio that is wrong. Opening the panel regenerates nothing.',
            'audiobookshelfApiDocs': 'Open the official Audiobookshelf API documentation. Does not upload audio or send your API key.',
            'scriptIngestUpload': 'Choose text: focus the upload control. Source facts appear only after the server accepts the text. Focusing starts no transcription.',
            'scriptIngestExisting': 'Accept text: focus the existing-file picker to reuse a source on the server. No script is generated by this shortcut.',
            'scriptIngestAnalyze': 'Focus the existing character-roster builder. Build and review speakers here; script generation supplies scene context. This shortcut starts no model task.',
            'scriptIngestGenerate': 'Generate script: focus the existing Generate Script action. The progress summary compares saved text with its prepared source, not the name of a file. This shortcut starts nothing.',
            'saveAbsConfig': 'Save the selected Audiobookshelf server and its API key in the OS credential store. Does not send the audiobook.',
            'loadAbsLibraries': 'Contact the selected Audiobookshelf server to list accessible libraries and folders. Does not upload audio.',
            'previewAbsSend': 'Check the current export and destination, then display their identity before you confirm sending. Contacts the server to check the destination.',
            'sendAbsExport': 'Upload the previewed export after rights confirmation. Local audio is retained. Verify delivery afterwards to confirm the remote file bytes.',
            'cancelAbsSend': 'Request cancellation of the active upload. The server may already have received bytes; the outcome remains unconfirmed until verified.',
            'loadAbsDeliveries': 'Show the current book?s saved delivery outcomes without uploading or retrying. Unconfirmed outcomes block duplicate sends.',
            'reconcileAbsDelivery': 'Download a candidate remote file and compare its complete size and SHA-256 with the recorded export. Only matching bytes confirm delivery.',
            'loadCalibreConfig': 'Read the saved catalog root and username from this app only. Does not contact the catalog or change the password.',
            'saveCalibreConfig': 'Save the catalog root and username, and store, keep, or clear the password as selected. Invalidates prior previews and unconfirmed captures. A successful save can retire a tokenless capture with unknown outcome; it does not claim the capture never ran or was cancelled. Does not start a download.',
            'browseCalibreRoot': 'Browse the saved catalog root and show one page of categories and books. Does not download a book.',
            'browseCalibreNextPage': 'Show the next page of the current catalog browse from the server-held token.',
            'browseCalibreStartPage': 'Return to the first page of the current catalog browse from the server-held token.',
            'openCalibreNav': 'Open the selected catalog category from the server-held navigation token. The displayed URL is never used as authority.',
            'approveCalibreReview': 'Approve exactly the cross-origin destination shown, then replay the pending browse or capture step once. Each new destination needs its own approval; approval never trusts the whole origin.',
            'cancelCalibreReview': 'Retire the pending cross-origin review and request cancellation of its capture job when present. A pending capture start is cancelled when its token arrives; cancellation is confirmed by job status.',
            'previewCalibreBook': 'Show the pure read-only provider metadata and source identity for the selected catalog book. Does not download or import it.',
            'startCalibreCapture': 'Explicitly capture the exact previewed source to a staged capture using its preview token. Does not import or select a book; cross-origin destinations need an exact review first.',
            'checkCalibreCaptureStatus': 'Read the status of this capture job by its job token. Does not start a new capture, retry a failed capture, or import anything.',
            'cancelCalibreCapture': 'Request cancellation of this capture job by its job token. An accepted cancel (cancelling) is not cancelled until status confirms it.',
            'discardCalibreCapture': 'Discard the captured staged file using its confirmation token. Does not delete a published book; importing disables discard.',
            'importCalibreCapture': 'Import the captured source exactly once using its confirmation token and SHA-256. Refreshes existing uploads and, for the current view, shows the extraction report. Does not select a book.',
            'acceptDocxPreview': 'Confirm the exact displayed DOCX extraction, retain its original archive and receipt, then select the derived text. Does not start generation.',
            'cancelDocxPreview': 'Discard this DOCX preview without selecting a new source. An acceptance already sent may retain confirmed files for recovery.',
            'openRetainedDocxDetails': 'Read bounded retained-file metadata, including partial DOCX groups and observed quota bytes. No content verification or deletion. Shows storage location and offline backup/remove guidance.',
            'soundAssetsImport': 'Import and verify the selected audio for reuse. It does not select a cue or change book audio.',
            'soundAssetsCancel': 'Request import cancellation. Cleanup may continue briefly; refresh the library before retrying.',
            'soundAssetsRefresh': 'Read retained sound assets and incomplete imports. Refreshing stops any current asset audition.',
            'soundAssetsCleanup': 'Remove only this incomplete import and release its reserved storage. Ready assets are retained.',
            'soundAssetsStart': 'Choose the audition start time in seconds within this sound. The preview lasts at most ten seconds.',
            'soundAssetsListen': 'Verify the retained sound and play up to ten seconds from the chosen start. Book audio is unchanged.',
            'clearM4bTitle': 'Intentionally leave the next M4B title empty. Clears this field and prevents a source suggestion or the default title from filling it.',
            'previewM4bPublication': 'Read captured EPUB metadata and cover suggestions for the selected book. Does not change project files or start generation.',
            'applyM4bPublication': 'Apply only your chosen suggestions to untouched fields and the source-cover selection. Export starts separately.',
            'clearM4bAppliedSuggestions': 'Clear values still owned by applied source suggestions and their cover selection. Manually edited values are kept.',
            'clearM4bSourceCover': 'Clear only the source-cover selection. Does not delete an uploaded cover image.',
            'refreshSourceScope': 'Refresh matching saved entries and current undo availability. Does not change the book.',
            'loadNextSourceScopeEntries': 'Show the next page of matching saved entries without changing the book.',
            'previewSourceScope': 'Check the selected source boundary and review removed wording, retained chunks, voices and verified audio. Does not apply the change.',
            'applySourceScope': 'Apply the reviewed shorter source scope if the book still matches the preview. Keeps retained audio and one exact undo; older exports need rebuilding.',
            'undoSourceScope': 'Restore the exact previous scope if the saved undo and protected files still match. Later edits can prevent undo.',
            'discardSourceScopeUndo': 'After confirmation, remove the saved scope undo and keep the current book. This ends the ability to undo that scope change.',
            'previewSetupChanges': 'Compare the current form with normalized saved settings. Preview does not save, reset the engine or contact a model. Credentials and prompt contents are hidden.',
            'closeSetupPreview': 'Close the settings preview without saving or changing form values.',
            'openSetupSettingsSection': 'Display this settings category while keeping edits in every category. Jump to this Setup section without changing or saving settings.',
            'openSetupSetting': 'Open the matching setting and move keyboard focus to its original control. Does not change its value.',
            'reviewLabelsOnlyPointer': 'Shows whether labels-only review is currently on, and opens its saved switch in Setup → Prompt studio. Does not change or save the setting.',
            'clearSetupSettingsSearch': 'Clear the settings search and its results without changing your configuration.',
            'clearSynthesisRecoveryWindows': 'Clear healthy indexed recovery artifacts while tasks are idle. Open Editor first to load the current book. Saved takes and unknown files are kept.',
            'reloadPageAfterConfirmation': 'Reload the page to use the running app’s latest files. Confirm first so unsaved work is not discarded accidentally.',
            'cycleTheme': 'Switch the app between its available light and dark themes.',
            'copyManualPrompt': 'Copy the current waiting task’s prompt so you can answer it in another model or chat tool.',
            'submitManualReply': 'Validate the pasted answer against the current manual request and continue the waiting task if it is accepted.',
            'autoConfigureSettings': 'Inspect the available hardware and fill suggested TTS settings into this form. Review and Save to apply them.',
            'loadConfig': 'Reload saved app settings into this form.',
            'toggleLlmKeyVisibility': 'Show or conceal the API key in this form. This changes its display, not the saved key.',
            'undoDeleteChunk': 'Restore the last deleted line using its server receipt. Recent deletions can be undone in reverse order for 30 minutes; other revisions or book changes refuse recovery.',
            'testLlmConnection': 'Contact the configured model endpoint to check that it can answer a test request.',
            'loadMissingPromptDefaults': 'Fill missing prompt fields with defaults while keeping existing prompt edits.',
            'savePromptPreset': 'Save the current prompt settings under a preset name for later reuse.',
            'deletePromptPreset': 'Remove the selected saved prompt preset.',
            'previewAttributionPrompt': 'Show the attribution prompt assembled from the current settings before running annotation.',
            'savePassPromptPreset': 'Save the prompt settings for this annotation pass as a reusable preset.',
            'deletePassPromptPreset': 'Remove the selected preset for this annotation pass.',
            'resetPrompts': 'Replace the prompt fields with their defaults.',
            'refreshSavedConfigFeedback': 'Refresh the saved-settings feedback shown beside the configuration form.',
            'requestTaskNotifications': 'Ask the browser for permission to show desktop notifications when tasks finish.',
            'buildCastList': 'Use the book input to build a list of characters for annotation.',
            'loadCastList': 'Refresh the cast-list editor from its saved data.',
            'cancelCastList': 'Request cancellation of the current cast-list task.',
            'scriptBatchSelectAll': 'Select or clear the saved books in the script-generation batch list.',
            'scriptBatchSort': 'Reorder the script-generation book list using the chosen sort order.',
            'startBookPreflight': 'Run a model sample test on the selected book before deciding whether to generate its full script.',
            'cancelBookPreflight': 'Cancel the current book preflight check.',
            'pauseResumeScript': 'Pause the script task or let a paused task continue.',
            'snapshotScript': 'Save an in-progress script snapshot so its current output can be inspected.',
            'cancelScript': 'Request cancellation of the current script-generation task.',
            'retryScriptGeneration': 'Retry script generation using its retained recovery state and current settings.',
            'pauseResumeBatchScript': 'Pause or resume the script-generation batch.',
            'cancelBatchScript': 'Request cancellation of the script-generation batch.',
            'findNicknames': 'Ask the configured model to find character names and aliases in the script.',
            'loadCharacterAliases': 'Refresh the character-alias editor from saved aliases.',
            'pauseResumeNicknames': 'Pause or resume the alias-detection task.',
            'cancelNicknames': 'Request cancellation of alias detection.',
            'reviewBatchSelectAll': 'Select or clear the saved books in the review batch list.',
            'loadReviewBatchScripts': 'Refresh the saved-book list used for batch review.',
            'reviewBatchSort': 'Reorder the review book list using the chosen sort order.',
            'startBatchReview': 'Review the selected saved scripts with the configured model and review settings.',
            'pauseResumeReview': 'Pause or resume review of the current script.',
            'cancelReview': 'Request cancellation of the current script review.',
            'pauseResumeBatchReview': 'Pause or resume the batch-review task.',
            'cancelBatchReview': 'Request cancellation of batch review.',
            'saveScript': 'Save the active annotated script to the book library under the entered name.',
            'previewNarratorSelection': 'Show which narrator voice the selected strategy, focus and version would choose. This does not generate or play audio.',
            'generatePersonas': 'Generate character personas and voice-design information from the current script.',
            'startPersonaRun': 'Run one part of advanced persona generation, using what the part before it saved.',
            'cancelPersonas': 'Request cancellation of persona generation.',
            'refreshPersonaVoiceResources': 'Refresh the characters, states and saved voice resources used for persona recovery.',
            'copyPersonaPrompt': 'Copy a persona-recovery prompt for the selected character and context.',
            'recoverPersona': 'Validate the pasted persona response and save it for the selected character or state.',
            'suggestVoices': 'Ask the model to suggest voice assignments for the current characters.',
            'applyAllVoiceSuggestions': 'Apply all currently displayed voice suggestions to the book’s assignments.',
            'clearVoiceSuggestions': 'Discard the displayed suggestions without applying them.',
            'createCast': 'Create a reusable cast for storing character-to-voice assignments.',
            'deleteCast': 'Delete the selected saved cast.',
            'openCastSave': 'Choose which current character voices to save into the selected cast.',
            'openCastApply': 'Match the selected cast’s members to characters in the current book before applying voices.',
            'openCastApplyBulk': 'Choose saved books to receive the selected cast’s voice assignments.',
            'generateDesignPreview': 'Synthesize the sample text using the voice description so you can hear the design before saving it.',
            'saveDesignedVoice': 'Save the generated preview and its matching description as a reusable designed voice.',
            'stopDesignedVoicePlayback': 'Stop the currently playing designed-voice preview.',
            'loadDesignedVoices': 'Refresh the saved designed-voice list.',
            'startPreparer': 'Transcribe and segment the selected recordings into training datasets using these preparation settings.',
            'cancelPreparer': 'Request cancellation of the active single-file or batch preparation task.',
            'loadPreparerOutputs': 'Refresh the completed training-dataset downloads.',
            'saveVoicelabConfig': 'Save the pipeline interpreter, model and search-folder settings.',
            'voicelabInspect': 'Inspect the selected input folder and show which voice datasets are available.',
            'openVoicelabSettings': 'Open the pipeline settings to correct missing dependency paths without starting work.',
            'copyVoicelabFailureDetails': 'Copy the displayed technical failure details, including private paths. Review and redact before sharing.',
            'startVoicelab': 'Preflight the selected stages and resources, then ask for confirmation before starting the pipeline.',
            'pauseResumeVoicelab': 'Pause or resume the Voice Lab pipeline.',
            'cancelVoicelab': 'Request cancellation of the Voice Lab pipeline.',
            'copyVoicelabDiagnostics': 'Copy a sanitized pipeline diagnostics summary for troubleshooting.',
            'refreshTtsDiagnostics': 'Read recent measured TTS operations without loading a model or starting a task.',
            'downloadTtsDiagnostics': 'Download the displayed bounded support report; it excludes book text, speaker names, paths, URLs and raw errors.',
            'downloadVoicelabDiagnostics': 'Download a sanitized pipeline diagnostics summary as JSON.',
            'uploadLoraDataset': 'Upload the selected dataset ZIP so it can be used for adapter training.',
            'loadLoraDatasets': 'Refresh the uploaded training-dataset list.',
            'startLoraTraining': 'Train a LoRA adapter from the selected dataset and settings.',
            'cancelLoraTraining': 'Request cancellation of the active adapter-training task.',
            'loadLoraModels': 'Refresh the installed and trained adapter list.',
            'runLoraTest': 'Generate test audio from the selected adapter, text and delivery instruction.',
            'dsbCreateProject': 'Create a dataset-building project for a voice description and sample rows.',
            'dsbDeleteProject': 'Delete the selected dataset-building project.',
            'dsbAddRow': 'Add a new editable sample row to this dataset project.',
            'dsbExport': 'Download the sample text, delivery and seed definitions as JSON. This does not include generated audio.',
            'dsbGenerateAll': 'Generate audio for project samples using the selected generation action.',
            'dsbCancel': 'Request cancellation of dataset sample generation.',
            'dsbSave': 'Package the completed audio samples and their text as a training dataset, using the selected reference sample.',
            'playSequence': 'Play the generated chunks in script order for review.',
            'startRender': 'Generate chunk audio using the selected render action and current voice assignments.',
            'cancelRender': 'Request cancellation of the current audio-rendering task.',
            'runDriftCheck': 'Compare generated chunks with their speaker references and flag possible voice drift for listening review.',
            'runOutlierCheck': 'Compare CPU acoustic proxies with at least eight same-character takes using the same effective voice. Experimental listening hints only: no automatic regeneration or quality certification.',
            'cancelOutlierCheck': 'Cancel the acoustic scan. Partial results are not saved; existing audio is unchanged.',
            'openTextDiff': 'Show the source-versus-script text comparison for inspecting changes.',
            'exportAudacity': 'Build an Audacity project from the generated audio and timeline.',
            'loadExportQualityReports': 'Show completed delivery checks and rejected attempts retained for the current book in this app session. File metadata is checked; audio is not rehashed or decoded.',
            'removeM4bCover': 'Remove the selected cover image from this export configuration.',
            'exportM4B': 'Export generated audio as an M4B audiobook with the entered metadata and chapter settings.',
            'buildReadalongSidecar': 'Build a JSON sidecar bound to the current MP3 export from the existing frame-exact timeline. Fresh-encodes the MP3 so text, timings and audio stay one immutable export. Downloads the sidecar when done.',
            'cancelReadalongSidecar': 'Request cancellation of the read-along sidecar build. Already published files are unchanged.',
            'buildReadaloudEpub': 'Build a source-preserving EPUB 3 read-aloud from the retained original EPUB and a fresh MP3 encode. Fails closed with the reason when sync cannot be justified.',
            'cancelReadaloudEpub': 'Request cancellation of the EPUB read-aloud build. Already published files are unchanged.',
            'openRetainedEpubDetails': 'Read bounded retained-EPUB metadata, including partial groups and observed quota bytes. No content verification or deletion.',
            'cancelM4B': 'Request cancellation of the current M4B export.',
            'saveChapterTemplatePreset': 'Save the current chapter filename pattern as a reusable preset.',
            'deleteChapterTemplatePreset': 'Delete the selected chapter filename preset.',
            'exportChapterTemplatePresets': 'Download the saved chapter filename presets as JSON.',
            'loadReports': 'Refresh the list of saved review reports.',
            'loadRunHistory': 'Refresh recorded task runs and their results.',
            'onBenchmarkPreflight': 'Validate the benchmark manifest and environment before enabling Start.',
            'onBenchmarkStart': 'Run the benchmark whose current manifest passed Preflight.',
            'onBenchmarkCancel': 'Request cancellation of the benchmark and wait for its current work to finish.',
            'loadCheckpoints': 'Refresh interrupted-review checkpoints and current batch-review progress.',
            'onExplainReport': 'Ask the configured model for an optional plain-language explanation of this report. Generated advice still needs checking.',
            'onCancelReportExplanation': 'Request cancellation of this explanation. An in-flight model call may finish before cancellation becomes terminal; the report is retained.',
            'loadExistingScriptUploads': 'Refresh book uploads available for script generation.',
            'onCopyRecoveryPrompt': 'Copy the prompt for the generation step waiting for manual recovery.',
            'onInjectRecoverySegmentation': 'Validate the pasted recovery answer and inject the accepted segmentation into the waiting run.',
            'onSkipRecoveryChunk': 'Continue with a fallback for this chunk: UNKNOWN speaker labels for failed attribution, or quote-based NARRATOR/SPOKEN segmentation. The text is retained.',
            'addCastListRow': 'Add an editable character entry to the cast list.',
            'rebuildCastList': 'Build the cast list of this book again with the current version of the app, after you confirm it.',
            'saveCastList': 'Save the cast-list entries shown in this editor.',
            'deleteCastList': 'Delete the saved cast list.',
            'addAliasRow': 'Add an editable character-name and alias row.',
            'saveCharacterAliases': 'Save the alias mappings shown in the editor.',
            'toggleCandidatePlayback': 'Play or stop this saved voice-candidate preview.',
            'favoriteVoiceCandidate': 'Toggle this candidate’s favorite marker for easier comparison later.',
            'selectVoiceCandidate': 'Use this saved candidate as the character’s active voice.',
            'deleteVoiceCandidate': 'Delete this saved voice candidate.',
            'regeneratePersona': 'Generate a new persona for this character or state using the current script evidence.',
            'generateAgeVersion': 'Generate an additional age-related voice version for this character.',
            'designFromChosenLine': 'Design the requested number of voice candidates from the chosen character line.',
            'openStatePersonaRecovery': 'Open manual persona recovery for this character state.',
            'removeStatePersona': 'Remove the saved persona for this state.',
            'editPersonaVoiceAudit': 'Edit the recorded link and reasoning between this persona and its assigned voice.',
            'setVoiceApproval': 'Record the selected review status for this persona or voice. This records your decision; it does not generate audio.',
            'setVoiceSectionsOpen': 'Expand or collapse all persona review sections. Each voice remembers its last state in this browser.',
            'addVoiceVersion': 'Save a named version of this character’s current voice settings.',
            'openVoiceStates': 'Show voice changes across the character’s states or timeline.',
            'suggestMoreVoices': 'Generate additional voice candidates for this character to compare.',
            'uploadCloneVoice': 'Choose a recording to import as this character’s cloning reference.',
            'playCloneVoice': 'Play or stop this voice’s current reference recording.',
            'deleteCloneVoice': 'Remove the selected cloning reference.',
            'openVoiceDesignEditor': 'Open this assigned designed voice in the Designer for editing.',
            'applyStableVoiceSeeds': 'Apply stable voice seeds so unchanged settings can produce repeatable takes.',
            'applyVoiceSuggestion': 'Apply this suggested voice assignment to its character.',
            'deleteCastMember': 'Remove this member from the saved cast.',
            'submitCastSave': 'Save the selected current-book voices into the cast using the displayed matching and threshold settings.',
            'renderCastMembers': 'Refresh the cast-member editor with the current selection and filtering settings.',
            'submitCastApply': 'Apply the displayed cast matches to this book’s character voices.',
            'castBulkSelectAll': 'Select or clear saved books in this cast-application list.',
            'loadCastBulkScripts': 'Refresh the saved-book list for applying a cast to multiple books.',
            'castBulkSort': 'Reorder the bulk cast-application book list.',
            'openCastApplyBulkMatch': 'Review character matches for the selected saved books before applying this cast.',
            'removeStylePoint': 'Remove this voice-change point from the character’s timeline.',
            'chooseMainVoiceStates': 'Choose the main voice for this character’s state timeline.',
            'applyVoiceStates': 'Save and apply the displayed voice-state timeline.',
            'clearVoiceStates': 'Clear this character’s saved voice-state timeline.',
            'recoverVoiceDraft': 'Restore this retained voice-edit draft for review.',
            'discardStoredVoiceDraft': 'Discard this retained voice-edit draft.',
            'discardVoiceEditsAndReload': 'Discard unsaved voice edits and reload the saved assignments.',
            'scrollToChunkRow': 'Jump to the script line referenced by this comparison result.',
            'retryDeliveryInstructions': 'Retry generation of delivery instructions using the retained recovery state.',
            'cancelDeliveryInstructions': 'Request cancellation of delivery-instruction generation.',
            'renderEditorQualityInbox': 'Filter saved unresolved-speaker, render-failure, missing-file and voice-drift findings. This does not start a quality check.',
            'showMoreEditorFindings': 'Show the next 50 matching saved findings.',
            'focusEditorReviewField': 'Focus the original selected-line field in the Editor table. Edits use its existing save controls.',
            'analyzeEditorSentenceGaps': 'Inspect quiet gaps between sentences in this saved English take. Shows read-only suggestions and reasons for skipped boundaries; audio and row pauses stay unchanged. Uses installed CPU speech recognition, with no automatic download.',
            'createEditorWordTiming': 'Estimate word/group times for this saved English line using the installed CPU ASR provider. No model download. Timing does not certify pronunciation.',
            'cancelEditorWordTiming': 'Request cancellation of word timing, retaining ownership until the worker exits and preserving existing audio.',
            'playEditorReviewLine': 'Play the selected line with its existing audio player, stopping sequence playback first.',
            'generateEditorReviewLine': 'Generate the selected line through the existing save, book-identity and GPU checks.',
            'selectEditorReviewLineById': 'Inspect this line without changing it or starting work.',
            'loadChunks': 'Refresh the chunk editor from the current book’s saved chunks.',
            'generateChunk': 'Generate audio for this script line using its current speaker and delivery settings.',
            'toggleChunkExpand': 'Show or hide this line’s expanded editing controls.',
            'insertChunkAfter': 'Insert a new editable script line immediately after this one.',
            'deleteChunk': 'Delete this script line.',
            'voiceChangesHere': 'Create a voice-change point starting at this line for its character.',
            'differentTake': 'Render this line again with a new seed to produce a different take.',
            'viewReport': 'Open this saved review report for reading and optional explanation.',
            'auditSavedScript': 'Inspect this saved script’s audit information before using it.',
            'loadScript': 'Load this saved book as the active script and its associated voice assignments.',
            'deleteScript': 'Delete this saved book.',
            'refreshWorkspaceView': 'Refresh selected-book facts, the saved-book list and running-task status. This does not start or resume generation.',
            'continueBookWorkspace': 'Refresh the selected book and open the next workflow screen. This does not replace a book or start a task.',
            'openWorkspaceSavedBook': 'Use the existing saved-book confirmation to load this book; replacing the active book is a separate confirmed action.',
            'openWorkspaceTask': 'Open this task’s screen and restore its existing status controls. No pause, resume, cancellation or new work is triggered by navigation.',
            'playDesignedVoice': 'Play this saved designed-voice preview.',
            'openDesignedVoiceForEdit': 'Load this saved voice’s description and sample into the Designer.',
            'deleteDesignedVoice': 'Delete this saved designed voice.',
            'deleteLoraDataset': 'Delete this uploaded training dataset.',
            'onToggleFavoriteAdapter': 'Toggle this adapter’s favorite marker.',
            'downloadBuiltinAdapter': 'Download the selected built-in adapter so it can be used locally.',
            'playLoraPreview': 'Play this adapter’s preview. If none is saved, generate a preview first; the first request may take longer.',
            'testLoraModel': 'Select this adapter in the test-audio controls.',
            'recoverLoraCheckpointSwap': 'Open recovery for an interrupted checkpoint promotion or rollback.',
            'openLoraCandidateComparison': 'Compare retained checkpoint candidates for this adapter.',
            'openLoraBlindReview': 'Open a blind listening review of retained adapter candidates.',
            'openLoraReviewHistory': 'Show saved listening-review history for this adapter.',
            'promoteLoraCandidate': 'Replace the active adapter with this retained checkpoint candidate.',
            'rollbackLoraPromotion': 'Restore the adapter backup retained before the last promotion.',
            'deleteLoraRollbackBackup': 'Delete the retained rollback backup.',
            'deleteLoraModel': 'Delete this trained adapter.',
            'submitLoraBlindReview': 'Save the ratings and notes from this blind listening review.',
            'clearLoraReviewHistory': 'Clear the saved listening-review history for this adapter.',
            'openLoraModelsTab': 'Open the Training tab’s adapter list to inspect pipeline results.',
            'dsbLoadProjects': 'Refresh the saved dataset-building project list.',
            'dsbOnProjectChange': 'Load the selected dataset-building project.',
            'dsbGenSample': 'Generate or regenerate this row’s audio using its text, delivery and seed.',
            'dsbRemoveRow': 'Remove this sample row from the dataset project.',
            'selectVoiceVersion': 'Replace the character’s current voice settings with the selected saved version.',
            'onVoiceReadyChange': 'Mark whether this character’s voice is ready to be used for audio generation.',
            'toggleVoiceType': 'Choose the synthesis mode for this character, such as a stock voice, clone or adapter.',
            'onDesignedVoiceSelect': 'Assign the selected saved designed voice to this character.',
            'handleCloneVoiceUpload': 'Import the selected recording and its required reference details for voice cloning.',
            'saveVoicesDebounced': 'Save the edited voice assignment settings after a short delay.',
            'loadSingleVoiceSourcePreview': 'Load a read-only excerpt of this book’s source text for inspection. It starts no generation job and does not change the source.',
            'previewSingleVoiceBook': 'Preview how one voice would apply to every character, reviewing the affected voices before confirming. It may flush your already-authorized pending edits, but applies nothing until you confirm.',
            'reapplyCastSaveThreshold': 'Recalculate which cast-save matches meet the displayed threshold.',
            'loadDesignLines': 'Load this character’s dialogue lines so one can be used to design a voice.',
        };

        const ITEM_HELP = {
            'skip-main-link': 'Move keyboard focus to the main content, bypassing the navigation menu. No settings change and no task starts.',
            'editor-line-waveform-retry': 'Try reading the selected take again after a waveform error. This only refreshes the sketch; it does not regenerate or change the audio.',
            'btn-editor-batch': 'Open the batch actions for the script: regenerate, repair or export several lines at once. Nothing runs until you pick an action.',
            'editor-tools-toggle': 'Open or close the tool drawer, which keeps the sound, rendition, mix, pronunciation, chapter and repair panels beside the line editor without leaving this tab.',
            'editor-drawer-scrim': 'Dims the page while the tool drawer is open. Clicking it closes the drawer and returns focus to the Tools button.',
            'editor-tools-close': 'Close the tool drawer and return focus to the Tools button. Closing changes no setting and discards nothing.',
            'translated-edition-refresh': 'Re-check which language pairs are installed on this machine. Does not download anything.',
            'translated-edition-create': 'Build a reviewable translation proposal for the first 25 saved Script rows. Proposal only: never changes the Script, source, or any language setting, and it refuses rather than download when Argos needs a sentence-splitter model that is not already installed. It belongs to the active book; re-opening the panel with nothing running shows the most recent saved preview for the current book, and another book\'s preview is never shown for this book.',
            'translated-edition-cancel': 'Request a stop for a running preview after the current row. A preview that has not finished building is saved as cancelled, never complete or approved; one already finished keeps its finished status.',
            'voices-open-casting': 'Open the casting library to browse designed voices from every book and use one for a character here.',
            'casting-refresh': 'Reload the casting library from the designed voices on disk, including review marks.',
            'casting-view-cards': 'Show the matching voices as cards with their description and controls.',
            'casting-view-table': 'Show the matching voices as a compact table.',
            'casting-play-all': 'Play every matching voice that has preview audio, one after another. Press again to stop.',
            'casting-review': 'Review the matching voices one at a time, starting with the first unreviewed one.',
            'casting-clear': 'Clear the search, dropdown filters and tone or texture chips.',
            'casting-more': 'Show the next 48 matching voices.',
            'casting-create-collection': 'Create a voice-library cast with the collection name, then choose catalogue voices to add to it.',
            'casting-match-collection': 'Review character mappings from this collection for the active book before applying them. Nothing is applied until you confirm.',
            'casting-review-prev': 'Go back to the previous voice in this review.',
            'casting-review-play': 'Play or stop this voice preview.',
            'casting-review-next': 'Go to the next voice in this review.',
            'casting-review-save-notes': 'Save the notes for this voice.',
            'casting-review-shortlist': 'Mark this voice Shortlist and move to the next one.',
            'casting-review-callback': 'Mark this voice Callback and move to the next one.',
            'casting-review-reject': 'Mark this voice Reject and move to the next one.',
            'roster-load': 'Load the selected source, cast, approved identities and saved undo. After an unconfirmed write, inspect saved state before another action.',
            'roster-export': 'Download the approved character identities and evidence. Unsaved draft edits are excluded.',
            'roster-recover': 'Restore the previous unsaved draft for this source and saved roster, then review it again.',
            'roster-seed': 'Start an empty identity draft from this source’s current cast. Add and locate supporting quotes before approval.',
            'roster-add': 'Add a character with a new identity to the draft. Supply its name and supporting source quote.',
            'roster-merge': 'Merge selected draft characters into the chosen surviving identity. Review aliases and evidence before approval.',
            'roster-split': 'Split one selected character into separate identities. Review each resulting character’s name and supporting quotes.',
            'roster-retire': 'Remove selected characters from the draft while retaining their retired identity history after approval.',
            'roster-previous': 'Show the previous page of draft characters.',
            'roster-next': 'Show the next page of draft characters.',
            'roster-preview': 'Check identity decisions and exact quotes against current saved inputs. Preview does not approve or change the cast.',
            'roster-approve': 'Approve the exact reviewed draft for future script generation and save one exact undo. Changed inputs refuse approval.',
            'roster-undo': 'Restore the cast and roster from before the last approval. Changed source or approved files prevent an unsafe rollback.',
            'roster-discard': 'Explicitly remove the saved undo while keeping the current cast and roster. Resolve it before another approval.',
            'settings-llm-advanced-toggle': 'Show or hide request timeouts and retry backoff for the selected LLM location. Expanding this group does not change its settings.',
            'script-recovery-inject': 'Paste a replacement model reply for the failed chunk, then validate it before applying it.',
            'config-save-button-top': 'Save the current configuration so subsequent tasks use these settings.',
            'config-save-button': 'Save the current configuration so subsequent tasks use these settings.',
            'llm-model-refresh': 'Ask the configured endpoint for its served model names and update the model picker.',
            'btn-gen-script': 'Generate an annotated script for the current book, using retained progress when available.',
            'btn-gen-script-fresh': 'Discard saved generation progress for this text and start again from its first chunk.',
            'btn-review-script': 'Review the current annotated script with the configured model and review settings.',
            'btn-review-fresh': 'Discards saved review progress and starts at batch 1 after confirmation. Keeps the current script, source, accepted corrections and user edits.',
            'btn-review-contextual-fresh': 'Discards saved review progress and starts contextual review at batch 1 after confirmation. Keeps the current script, source, accepted corrections and user edits.',
            'btn-review-batch-fresh': 'Discards saved review progress for selected books and starts at batch 1 after confirmation. Keeps each current script, source, accepted corrections and user edits.',
            'btn-review-script-contextual': 'Review script entries with surrounding context using the selected context-window setting.',
            'btn-review-context-mode': 'Switches between Entries and Characters; each keeps its own value. Changing the mode or value counts as a new review: a finished review is not reused and a paused one will not resume under the new setting. The default (4 entries) matches older reviews, so those are not redone.',
            'speaker-review-load': 'Refresh available label-review sources and saved references.',
            'speaker-review-preview': 'Preview speaker-label disagreements and the excerpts that a review would send to the model.',
            'speaker-review-start': 'Start the previewed speaker-label review after the required source/reference consent.',
            'speaker-review-cancel': 'Request cancellation of the current speaker-label review.',
            'speaker-review-cancel-previous': 'Request cancellation of the previous speaker-label review still running.',
            'speaker-review-refresh': 'Refresh the status and result of this speaker-label review.',
            'editor-chapter-start': 'Render the chosen chapters with the current voices and settings. Other chapters’ audio is left as it is.',
            'editor-chapter-refresh': 'Reload the chapter progress map from the current lines.',
            'btn-merge': 'Merge generated chunk audio into the combined output using the configured pauses.',
            'chapter-preview-btn': 'Preview chapter boundaries and filenames for the current export settings.',
            'chapter-export-btn': 'Export the selected chapters into individual audio files.',
            'chapter-cancel-btn': 'Request cancellation of chapter export.',
            'readalong-include-text': 'Include the script text in the downloadable sidecar. Unchecked sidecars contain timings only.',
            'readalong-cancel-btn': 'Request cancellation of the read-along sidecar build.',
            'readaloud-cancel-btn': 'Request cancellation of the EPUB read-aloud build.',
            'btn-cancel-merge': 'Request cancellation of the audio merge.',
            'clone-import-submit': 'Validate the transcript and permission confirmation, then import this reference recording.',
            'clone-cleanup-prepare': 'Prepare and verify a separate full-length candidate using the selected gain and DC options. This does not import it or change the selected voice.',
            'clone-cleanup-accept': 'After transcript, rights and both listening confirmations, accept the verified candidate as a new immutable reference. The selected voice does not change automatically.',
            'clone-cleanup-reject': 'Discard the pending preview if present; already accepted voices remain in the library. The selected voice and source recording are unchanged.',
            'manual-copy-close': 'Close the manual-copy dialog.',
            'preset-editor-cancel': 'Close this preset editor without saving its changes.',
            'preset-editor-submit': 'Save the entered preset name and description.',
            'confirmModalCancel': 'Dismiss this confirmation without performing the proposed action.',
            'confirmModalOk': 'Confirm the specific action described in this dialog.',
            'dsb-import-button': 'Choose sample definitions in a JSON file to import into this dataset project.',
            'dsb-btn-gen-all': 'Generate audio for dataset sample rows that still need it.',
            'dsb-btn-regen-all': 'Regenerate audio for every sample row in the selected dataset project.',
            'cast-save-threshold': 'Minimum line count used to preselect characters whose voices will be saved to this cast.',
            'btn-cast-apply-bulk-submit': 'Apply the reviewed cast-to-character matches to the selected saved books.',
            'blind-rating': 'Your overall listening score for this blind comparison, from 1 to 5.',
            'blind-notes': 'Notes on what you heard in this blind listening comparison.',
            'blind-pref-a': 'Record that you preferred sample A in this blind comparison.',
            'blind-pref-b': 'Record that you preferred sample B in this blind comparison.',
            'blind-pref-tie': 'Record that you had no preference between the two samples.',
            'workspace-collection-show': 'Show progress for the selected saved books without opening, loading or changing any book.',
        };

        const NAV_HELP = {
            'home': 'View the selected book’s saved progress, open its next workflow screen and inspect running work. Viewing does not start generation.',
            'setup': 'Configure the model connection, synthesis settings and prompts used by the app.',
            'script': 'Import a book, annotate its script, review speaker labels and save the result.',
            'voices': 'Assign and review each character’s voice, references and changes over time.',
            'editor': 'Edit script lines and generate or listen to their individual audio chunks.',
            'audio': 'Listen to combined audio and export the audiobook or individual chapters.',
            'designer': 'Create a reusable voice from a description and a spoken sample.',
            'casting': 'Browse, review and cast designed voices from every book.',
            'preparer': 'Turn recordings into transcribed, segmented voice-training datasets.',
            'dataset-builder': 'Write sample rows and generate audio to build a voice-training dataset.',
            'training': 'Upload training data, train adapters and compare or test saved models.',
            'voicelab': 'Run the voice-dataset, training, evaluation, profiling and naming pipeline.',
            'reports': 'Read review reports, task history, checkpoints and benchmark status.',
        };

        const DYNAMIC_FIELD_HELP = {
            '.design-line-select': 'Character dialogue line used as the spoken sample for voice design.',
            '.design-count': 'Number of voice candidates to design from the chosen line.',
            '.voice-ready': 'Whether this character’s voice is ready for audio generation.',
            '.voice-seed': 'Seed for this voice configuration. -1 requests a random seed.',
            '.alias-select': 'Character whose voice settings this name should share as an alias.',
            '.voice-type': 'Synthesis mode for this character: stock, built-in adapter, clone, trained adapter, design or ensemble.',
            '.voice-select': 'Stock CustomVoice speaker used for this character.',
            '.character-style': 'Character-specific delivery or accent instructions for the stock voice.',
            '.builtin-lora-select': 'Installed built-in adapter assigned to this character.',
            '.builtin-lora-style': 'Character-specific style instruction used with the built-in adapter.',
            '.designed-voice-select': 'Saved recording or designed voice used as this character’s cloning reference.',
            '.ref-text': 'Exact transcript of the cloning reference recording.',
            '.persona-description': 'Saved persona description associated with this character’s voice.',
            '.ref-audio': 'Path to the recording used as this character’s cloning reference.',
            '.lora-adapter-select': 'Trained adapter used to synthesize this character’s dialogue.',
            '.lora-character-style': 'Character-specific style instruction used with the trained adapter.',
            '.voice-presentation': 'Optional, user-confirmed description of how this character should sound. Used by model-based voice suggestions; saving it does not change the assigned voice or rendered audio.',
            '.design-description': 'Base description for this character’s designed voice; per-line delivery notes are appended.',
            '.ensemble-member': 'Include this character’s assigned voice in the combined ensemble.',
            '.cast-list-name': 'Canonical character name or description used in this book’s cast list.',
            '.cast-list-aliases': 'Other names for this cast member, separated by commas.',
            '.nick-alias': 'Alias or nickname to associate with a canonical character name.',
            '.nick-canonical': 'Canonical character name that this alias or nickname should resolve to.',
            '.cast-save-check': 'Include this character’s configured voice when saving the cast.',
            '.cast-save-scope': 'Whether this narrator assignment is shared or limited to its displayed scope.',
            '.cast-apply-check': 'Apply the selected saved cast voice to this character.',
            '.cast-apply-target': 'Saved cast member whose voice should be assigned to this character.',
            '.voice-state-source': 'Voice assignment used from this character-state boundary onward.',
            '.script-batch-upload-check': 'Include this existing uploaded book in the batch script-generation queue.',
            '.review-batch-check': 'Include this saved script in the batch review.',
            '.cast-bulk-check': 'Include this saved book when applying the selected cast to multiple books.',
            '.chunk-text': 'Words spoken in this script line. Saving changes can require regenerating its audio.',
            '.chunk-instruct': 'Delivery instruction for this script line’s audio.',
            '[data-voice-roster="speaker"]': 'Speaker assigned to this script line.',
            '[data-voice-roster="alias"]': 'Canonical character whose voice settings this alias should share.',
            '[data-direction]': 'Direction of the proposed alias mapping: the alias will resolve to the selected canonical name.',
            '[data-apply]': 'Review and confirm saving this one alias in the shared registry for later Review runs. This does not rewrite the current script.',
        };

        const CHANGED_FIELD_HELP = {
            "updateChunk": {
                "speaker": "Speaker assigned to this script line.",
                "text": "Words spoken in this script line. Edit the text before regenerating its audio.",
                "instruct": "Delivery or emotion instruction for this script line.",
                "style": "Style instruction for this script line.",
                "pause_after": "Pause after this script line, in milliseconds. Leave blank to use the default pause."
            },
            "dsbUpdateRow": {
                "emotion": "Emotion or delivery style used when synthesizing this sample.",
                "text": "Words spoken in this dataset sample.",
                "seed": "Sample seed. Blank or -1 uses the project seed; a non-negative value overrides it."
            }
        };

        // Help ids are the stable keys of the maps above, so each catalog key is
        // derived from its id and field, not from the English sentence: editing a
        // typo in a `what` must not invalidate three translations (design 3.9).
        const HELP_CATALOG_KINDS = Object.freeze({
            FIELD_HELP: 'field',
            ACTION_HELP: 'action',
            ITEM_HELP: 'item',
            NAV_HELP: 'nav',
            DYNAMIC_FIELD_HELP: 'dynamic',
            CHANGED_FIELD_HELP: 'changed',
        });

        function getHelpCatalogKey(kind, id, field = null) {
            if (!Object.hasOwn(HELP_CATALOG_KINDS, kind)) {
                throw new Error('Unknown help map: ' + kind);
            }
            const slug = String(id).toLowerCase().replace(/[^a-z0-9_-]+/g, '-').replace(/^-+|-+$/g, '');
            const key = 'help.' + HELP_CATALOG_KINDS[kind] + '.' + slug;
            return field === null ? key : key + '.' + field;
        }

        // The English of every map entry is the catalog source (harvested by
        // tools/i18n/extract_ui_catalog.py); t() only replaces it when the
        // selected locale has a translation, so an unkeyed entry stays English.

        // Help prose quotes prompt placeholders literally ({chunk}, {roster}).
        // Feed each one back as its own text so formatting keeps it on screen
        // instead of treating it as a missing value. Catalog parity still pins
        // the placeholder set per locale, so a translation cannot drop one.
        function formatHelpText(key, english, locale) {
            const values = {};
            for (const match of english.matchAll(/\{([a-zA-Z][a-zA-Z0-9_]*)\}/g)) {
                values[match[1]] = match[0];
            }
            return t(key, english, values, locale);
        }

        /** The tooltip text for one entry: what it does, then any sourced recommendation. */
        function getFieldHelpText(entry, id, locale = getUiLocale()) {
            let text = formatHelpText(getHelpCatalogKey('FIELD_HELP', id, 'what'), entry.what, locale);
            if (entry.recommend) {
                text = joinUiSentences([text, t('help.field.recommended', 'Recommended: {recommend} (source: {source})', {
                    recommend: formatHelpText(getHelpCatalogKey('FIELD_HELP', id, 'recommend'), entry.recommend, locale),
                    source: formatHelpText(getHelpCatalogKey('FIELD_HELP', id, 'source'), entry.source, locale),
                }, locale)], locale);
            }
            return text;
        }

        const HELP_ITEMS = 'input:not([type="hidden"]),select,textarea,button,a[href],summary,audio[controls],video[controls],[role="button"],[onclick]';
        const helpTipOwners = new WeakMap();
        const fieldHelpHandlers = new Set(['selectVoiceVersion', 'onVoiceReadyChange', 'toggleVoiceType', 'onDesignedVoiceSelect', 'handleCloneVoiceUpload', 'loadDesignLines', 'reapplyCastSaveThreshold']);

        function getHelpEntry(registry, key) {
            return Object.hasOwn(registry, key) ? registry[key] : null;
        }

        function getItemHelpText(control, locale = getUiLocale()) {
            if (control.type === 'hidden') { return ''; }
            if (control.type === 'file' && (control.hidden || control.style.display === 'none')) { return ''; }
            if (control.id === 'theme-toggle' && control.getAttribute('aria-label')) { return control.getAttribute('aria-label'); }
            if (control.id.startsWith('tp-bracket-role-')) { return getFieldHelpText(FIELD_HELP['tp-bracket-roles'], 'tp-bracket-roles', locale); }
            if (getHelpEntry(FIELD_HELP, control.id)) { return getFieldHelpText(FIELD_HELP[control.id], control.id, locale); }
            if (getHelpEntry(ITEM_HELP, control.id)) { return formatHelpText(getHelpCatalogKey('ITEM_HELP', control.id), ITEM_HELP[control.id], locale); }
            if (control.dataset.helpKey && getHelpEntry(ACTION_HELP, control.dataset.helpKey)) { return formatHelpText(getHelpCatalogKey('ACTION_HELP', control.dataset.helpKey), ACTION_HELP[control.dataset.helpKey], locale); }
            if (control.classList.contains('nav-link') && getHelpEntry(NAV_HELP, control.dataset.tab)) { return formatHelpText(getHelpCatalogKey('NAV_HELP', control.dataset.tab), NAV_HELP[control.dataset.tab], locale); }
            for (const [selector, text] of Object.entries(DYNAMIC_FIELD_HELP)) {
                if (control.matches(selector)) { return formatHelpText(getHelpCatalogKey('DYNAMIC_FIELD_HELP', selector), text, locale); }
            }
            const handler = ['onclick', 'onchange', 'oninput', 'onfocus'].map(name => control.getAttribute(name) || '').join(';');
            for (const [name, fields] of Object.entries(CHANGED_FIELD_HELP)) {
                const match = new RegExp('\\b' + name + '\\([^,]+,\\s*[\'"]([^\'"]+)[\'"]').exec(handler);
                if (match && getHelpEntry(fields, match[1])) { return formatHelpText(getHelpCatalogKey('CHANGED_FIELD_HELP', name, match[1]), fields[match[1]], locale); }
            }
            for (const match of handler.matchAll(/\b([A-Za-z_$][\w$]*)\s*\(/g)) {
                if (getHelpEntry(ACTION_HELP, match[1]) && (!control.matches('input,select,textarea') || fieldHelpHandlers.has(match[1]))) { return formatHelpText(getHelpCatalogKey('ACTION_HELP', match[1]), ACTION_HELP[match[1]], locale); }
            }
            if (handler.includes("closest('.cast-list-row').remove()")) { return t('help.item.cast-row-remove', 'Remove this cast-list row from the editor. Save the cast list to retain the edit.', {}, locale); }
            if (handler.includes("closest('.nick-alias-row').remove()")) { return t('help.item.alias-row-remove', 'Remove this alias row from the editor. Save the aliases to retain the edit.', {}, locale); }
            if (control.classList.contains('navbar-brand')) { return t('help.item.brand', 'Return to the app’s Setup view.', {}, locale); }
            if (handler.includes("'auto-config-banner'")) { return t('help.item.auto-config-banner', 'Dismiss the suggested-settings notice while keeping the values shown in the form.', {}, locale); }
            if (handler.includes("'prompt-preview-panel'")) { return t('help.item.prompt-preview-close', 'Close the prompt preview without changing the current prompt settings.', {}, locale); }
            if (handler.includes('[data-tab=dataset-builder]')) { return t('help.item.dataset-builder-link', 'Open the Dataset tab to build a new training dataset.', {}, locale); }
            if (handler.includes("'chapter-preset-import'")) { return t('help.item.chapter-preset-import', 'Choose a JSON file containing chapter filename presets to import.', {}, locale); }
            if (handler.includes("'lora-comparison-panel'")) { return t('help.item.lora-comparison-close', 'Close the adapter comparison or listening-review panel.', {}, locale); }
            if (handler.includes("'stale-build-banner'")) { return t('help.item.stale-build-dismiss', 'Dismiss the notice about changed app files without reloading the page.', {}, locale); }
            if (handler.includes("'unsupported-python-banner'")) { return t('help.item.unsupported-python-dismiss', 'Close the notice about the old Python version. The yellow badge under the build number opens it again.', {}, locale); }
            if (control.hasAttribute('data-config-save-action')) { return t('help.item.config-save-action', 'Save the current app configuration.', {}, locale); }
            if (control.dataset.bsDismiss === 'modal') { return t('help.item.modal-dismiss', 'Close this dialog without confirming its pending action.', {}, locale); }
            if (control.dataset.bsDismiss === 'toast') { return t('help.item.toast-dismiss', 'Dismiss this notification.', {}, locale); }
            if (control.tagName === 'BUTTON' && control.closest('.chunk-actions')) { return t('help.item.chunk-generate', 'Generate this script line’s audio using its current text, delivery and assigned voice.', {}, locale); }
            if (control.tagName === 'INPUT' && control.id.startsWith('script-batch-narrator-')) { return t('help.item.script-batch-narrator', 'Exact character name to use as narrator for this book in the batch. Leave blank to use the normal narrator assignment.', {}, locale); }
            if (control.tagName === 'TEXTAREA' && control.hasAttribute('readonly') && control.closest('#script-recovery-panel')) { return t('help.item.script-recovery-compare', 'Source text or batch entries for the failed chunk. Compare these with the replacement model reply.', {}, locale); }
            if (control.tagName === 'TEXTAREA' && control.closest('#manual-llm-retained-replies')) { return t('help.item.manual-retained-reply', 'Read-only copy of an earlier model reply, retained so an unsent response is not lost.', {}, locale); }
            if (control.tagName === 'BUTTON' && control.disabled && (control.getAttribute('aria-label') || '').startsWith('Candidate ') && (control.getAttribute('aria-label') || '').endsWith(' is in use')) { return t('help.item.candidate-in-use', 'This saved voice candidate is already assigned to the character.', {}, locale); }
            if (control.tagName === 'A' && control.closest('.toast-body')) { return t('help.item.toast-undo', 'Undo the recently deleted script line while this undo action remains available.', {}, locale); }
            if (control.tagName === 'A' && (control.getAttribute('href') || '').startsWith('https://github.com/')) { return t('help.item.github-steps', 'Open the page with these steps on GitHub in a new tab. It needs an internet connection and changes nothing in the app.', {}, locale); }
            if (control.tagName === 'A' && (control.getAttribute('href') || '').startsWith('/api/logs/')) { return t('help.item.task-log-download', 'Download the full task log for troubleshooting.', {}, locale); }
            if (control.dataset.bsToggle === 'collapse') {
                return control.dataset.bsTarget === '#navbarNav' ? t('help.item.navbar-collapse', 'Show or hide the app navigation menu.', {}, locale) : t('help.item.section-collapse', 'Show or hide this section’s additional settings.', {}, locale);
            }
            if (control.tagName === 'SUMMARY') { return (control.getAttribute('title') ?? helpNativeTitles.get(control) ?? '').trim() || t('help.item.summary-toggle', 'Show or hide the details described by this heading.', {}, locale); }
            if (control.matches('audio[controls],video[controls]')) { return t('help.item.media-preview', 'Play, pause or seek through this media preview and adjust its volume. Playback does not regenerate the audio.', {}, locale); }
            if (control.hasAttribute('download')) { return t('help.item.download-file', 'Download this file to your computer.', {}, locale); }
            return (control.getAttribute('title') ?? helpNativeTitles.get(control) ?? '').trim();
        }

        let activeHelp = null;
        let helpTimer = null;
        let helpPointer = null;
        let helpIntent = null;
        const helpDescriptions = new WeakMap();
        const helpNativeTitles = new WeakMap();
        const helpTitleNames = new WeakMap();
        const helpDisabledWrappers = new WeakMap();
        const helpLabelAttributes = new WeakMap();

        function isHelpVisible(control) {
            if (!control.isConnected || !control.getClientRects().length) { return false; }
            const style = window.getComputedStyle?.(control);
            return !style || (style.visibility !== 'hidden' && style.visibility !== 'collapse');
        }


        function disposeHelpTooltip(tip) {
            if (activeHelp === tip) { cancelHelp(); }
            if (typeof bootstrap !== 'undefined') { bootstrap.Tooltip.getInstance?.(tip)?.dispose(); }
        }

        function cancelHelp() {
            helpIntent = null;
            clearTimeout(helpTimer);
            helpTimer = null;
            if (activeHelp && typeof bootstrap !== 'undefined') {
                const popupId = helpDescriptions.get(activeHelp);
                const live = (activeHelp.getAttribute('aria-describedby') || '').split(/\s+/).filter(id => id && id !== popupId).join(' ');
                bootstrap.Tooltip.getInstance?.(activeHelp)?.dispose();
                if (helpDescriptions.has(activeHelp)) {
                    if (live) { activeHelp.setAttribute('aria-describedby', live); }
                    else { activeHelp.removeAttribute('aria-describedby'); }
                    helpDescriptions.delete(activeHelp);
                }
            }
            activeHelp = null;
        }

        function removeItemHelp(control) {
            const wrapper = helpDisabledWrappers.get(control);
            disposeHelpTooltip(wrapper || control);
            if (wrapper) {
                if (!helpLabelAttributes.has(wrapper) && control.parentElement === wrapper && wrapper.parentElement) { wrapper.insertAdjacentElement('afterend', control); }
                const saved = helpLabelAttributes.get(wrapper);
                if (saved) {
                    for (const [name, value] of Object.entries(saved)) {
                        if (value === null) { wrapper.removeAttribute(name); }
                        else { wrapper.setAttribute(name, value); }
                    }
                    helpLabelAttributes.delete(wrapper);
                } else { wrapper.remove(); }
                helpTipOwners.delete(wrapper);
                helpDisabledWrappers.delete(control);
            }
            control.removeAttribute('data-help-tip');
            control.removeAttribute('data-help-covered');
            control.removeAttribute('data-bs-title');
        }

        function renderItemHelp(control) {
            captureUiAuthoredAttributes(control);
            const nativeTitle = control.getAttribute('title');
            if (nativeTitle !== null) {
                helpNativeTitles.set(control, nativeTitle);
                const name = control.getAttribute('aria-label');
                if (!control.hasAttribute('aria-labelledby') &&
                        ((!name && !control.textContent.trim() && !control.labels?.length) ||
                        (helpTitleNames.has(control) && name === helpTitleNames.get(control)))) {
                    control.setAttribute('aria-label', nativeTitle);
                    helpTitleNames.set(control, nativeTitle);
                }
            }
            const text = getItemHelpText(control);
            if (!text) { removeItemHelp(control); return; }
            control.removeAttribute('title');
            let wrapper = helpDisabledWrappers.get(control);
            const disabled = control.matches(':disabled');
            // The Editor puts the delivery label immediately before its field.
            // Looking up labels across the document and measuring visibility per
            // line forces layout after each insertion in a clone-only book.
            const lineLabel = disabled && control.classList.contains('chunk-instruct')
                && control.previousElementSibling?.control === control ? control.previousElementSibling : null;
            if (wrapper && (!disabled || (!helpLabelAttributes.has(wrapper) && control.parentElement !== wrapper) || !wrapper.isConnected)) {
                removeItemHelp(control);
                wrapper = null;
            }
            if (disabled && !wrapper) {
                wrapper = lineLabel || Array.from(control.labels || []).find(label =>
                    !helpTipOwners.has(label) && !label.hasAttribute('onclick') &&
                    !Array.from(label.querySelectorAll('a[href],button,select,textarea,input')).some(item => item !== control));
                if (wrapper) {
                    const saved = {};
                    for (const name of ['tabindex', 'role', 'aria-label', 'aria-describedby', 'data-help-tip', 'data-bs-title', 'title']) {
                        saved[name] = wrapper.getAttribute(name);
                    }
                    helpLabelAttributes.set(wrapper, saved);
                    captureUiAuthoredAttributes(wrapper);
                    wrapper.removeAttribute('title');
                } else {
                    wrapper = document.createElement('span');
                    wrapper.className = 'help-disabled-control' +
                        (control.matches('.form-control,.form-select,.form-range') ? ' help-disabled-block' : '');
                    control.insertAdjacentElement('afterend', wrapper);
                    wrapper.appendChild(control);
                }
                helpDisabledWrappers.set(control, wrapper);
                helpTipOwners.set(wrapper, control);
            }
            const trigger = wrapper || control;
            if (wrapper) {
                wrapper.tabIndex = lineLabel || (isHelpVisible(control) && isHelpVisible(wrapper)) ? 0 : -1;
                wrapper.setAttribute('role', 'group');
                wrapper.setAttribute('aria-label', control.getAttribute('aria-label') ||
                    lineLabel?.textContent.trim() || control.labels?.[0]?.textContent?.trim() || control.textContent.trim() || text);
                const descriptions = [helpLabelAttributes.get(wrapper)?.['aria-describedby'], control.getAttribute('aria-describedby'), helpDescriptions.get(wrapper)].filter(Boolean).join(' ');
                if (descriptions && wrapper.getAttribute('aria-describedby') !== descriptions) { wrapper.setAttribute('aria-describedby', descriptions); }
                else if (!descriptions && wrapper.hasAttribute('aria-describedby')) { wrapper.removeAttribute('aria-describedby'); }
                control.removeAttribute('data-help-tip');
                control.removeAttribute('data-bs-title');
            }
            if (trigger.getAttribute('data-bs-title') !== text) {
                const intent = helpIntent;
                disposeHelpTooltip(trigger);
                trigger.setAttribute('data-bs-title', text);
                if (intent?.trigger === trigger) { scheduleHelp(trigger, intent.source); }
            }
            trigger.setAttribute('data-help-tip', '');
            control.setAttribute('data-help-covered', '');
        }

        function renderHelpTips(root = document) {
            // A tab or theme change can also reach the table through an ancestor.
            // Enabled row controls use the delegated hover and focus handlers.
            if (root.closest?.('#chunks-table-body')) {
                if (root.matches(':disabled') || helpDisabledWrappers.has(root)) { renderItemHelp(root); }
                root.querySelectorAll('textarea[disabled]').forEach(renderItemHelp);
                return;
            }
            if (root.nodeType === 1 && root.matches(HELP_ITEMS)) { renderItemHelp(root); }
            root.querySelectorAll?.(HELP_ITEMS).forEach(control => {
                if (!control.closest('#chunks-table-body')) { renderItemHelp(control); }
            });
        }

        function getHelpTrigger(target) {
            if (target?.closest?.('#chunks-table-body')) {
                const item = target.closest(HELP_ITEMS) || target.closest('label')?.control;
                if (item && !item.hasAttribute('data-help-covered')) { renderItemHelp(item); }
            }
            const direct = target?.closest?.('[data-help-tip]');
            if (direct) { return direct; }
            const label = target?.closest?.('label');
            const control = label?.control;
            return control && !label.hasAttribute('title') ? helpDisabledWrappers.get(control) ||
                (control.hasAttribute('data-help-tip') ? control : null) : null;
        }

        function scheduleHelp(trigger, source) {
            cancelHelp();
            if (!trigger) { return; }
            // The tooltip text is read at display time, so a UI-locale change
            // applies to the next tooltip without repainting every control.
            const owner = helpTipOwners.get(trigger) || trigger;
            const current = getItemHelpText(owner);
            if (current && trigger.getAttribute('data-bs-title') !== current) {
                trigger.setAttribute('data-bs-title', current);
            }
            helpIntent = {trigger, source};
            activeHelp = trigger;
            helpTimer = setTimeout(() => {
                helpTimer = null;
                if (activeHelp !== trigger || !trigger.isConnected ||
                        !isHelpVisible(trigger) || (helpTipOwners.has(trigger) && !isHelpVisible(helpTipOwners.get(trigger))) || helpIntent?.trigger !== trigger) {
                    cancelHelp(); return;
                }
                const described = trigger.getAttribute('aria-describedby');
                const instance = bootstrap.Tooltip.getOrCreateInstance(trigger, {
                    trigger: 'manual', html: false, animation: false, placement: 'top',
                    fallbackPlacements: ['top', 'bottom'], customClass: 'help-tooltip',
                    title: trigger.getAttribute('data-bs-title')
                });
                instance.show();
                const popupId = trigger.getAttribute('aria-describedby');
                helpDescriptions.set(trigger, popupId);
                const popup = document.getElementById(popupId);
                if (popup) { popup.style.pointerEvents = 'none'; }
                if (described && popupId) {
                    trigger.setAttribute('aria-describedby', described + ' ' + popupId);
                }
            }, 500);
        }

        function ensureHelpTooltips() {
            if (!window._helpTooltips && typeof bootstrap !== 'undefined') {
                window._helpTooltips = true;
                const body = document.body;
                body.addEventListener('pointerover', event => {
                    const next = getHelpTrigger(event.target);
                    if (next !== helpPointer) { helpPointer = next; scheduleHelp(next, 'pointer'); }
                }, true);
                body.addEventListener('pointerout', event => {
                    const next = getHelpTrigger(event.relatedTarget);
                    if (next !== helpPointer) {
                        helpPointer = next;
                        if (next || helpIntent?.source === 'pointer') { scheduleHelp(next, 'pointer'); }
                    }
                }, true);
                body.addEventListener('focusin', event => {
                    scheduleHelp(getHelpTrigger(event.target), 'focus');
                }, true);
                body.addEventListener('focusout', event => {
                    if (helpIntent?.source === 'focus') { scheduleHelp(getHelpTrigger(event.relatedTarget), 'focus'); }
                }, true);
                body.addEventListener('keydown', event => {
                    if (event.key === 'Escape') { cancelHelp(); }
                }, true);
                for (const name of ['pointerdown', 'click', 'hide.bs.modal', 'hide.bs.collapse']) {
                    body.addEventListener(name, cancelHelp, true);
                }
                for (const name of ['blur', 'pagehide', 'hashchange', 'popstate', 'resize']) {
                    window.addEventListener(name, cancelHelp, true);
                }
                document.addEventListener('visibilitychange', cancelHelp);
            }
            if (window._helpObserver || typeof MutationObserver === 'undefined') { return; }
            window._helpObserver = new MutationObserver(records => {
                if (activeHelp && (!activeHelp.isConnected || !activeHelp.getClientRects().length)) { cancelHelp(); }
                for (const record of records) {
                    if (record.target.closest?.('#chunks-table-body')) {
                        if (record.type === 'attributes') {
                            if (record.attributeName === 'disabled' || helpDisabledWrappers.has(record.target)) {
                                renderItemHelp(record.target);
                            }
                        } else {
                            for (const node of record.addedNodes) {
                                if (node.nodeType === 1 && node.isConnected) { renderHelpTips(node); }
                            }
                        }
                        continue;
                    }
                    if (record.type === 'attributes') {
                        renderHelpTips(record.target);
                        continue;
                    }
                    const owner = record.target.closest?.(HELP_ITEMS);
                    if (owner?.isConnected) { renderItemHelp(owner); }
                    for (const node of record.removedNodes) {
                        if (node.nodeType !== 1) { continue; }
                        const removed = node.matches(HELP_ITEMS) ? [node] : [];
                        removed.push(...node.querySelectorAll(HELP_ITEMS));
                        for (const control of removed) {
                            if (!control.isConnected) { removeItemHelp(control); }
                        }
                    }
                    for (const node of record.addedNodes) {
                        if (node.nodeType === 1 && node.isConnected) { renderHelpTips(node); }
                    }
                }
            });
            window._helpObserver.observe(document.body, {childList: true, subtree: true,
                attributes: true, attributeFilter: ['hidden', 'style', 'disabled', 'title', 'id', 'open',
                    'onclick', 'onchange', 'oninput', 'onfocus', 'data-help-key', 'class', 'aria-describedby']});
        }

        renderHelpTips();
        ensureHelpTooltips();
