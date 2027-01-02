# API reference

**Voice-save migration:** Previously unbound `/api/save_voice_config` clients must migrate.
Before editing, capture `GET /api/voice_config/snapshot`, then send
`{"revision": snapshot.revision, "book_token": snapshot.book_token, "voices": changes}`
to `POST /api/voice_config/save`, as the current UI does. The legacy raw-map
examples below require both originating snapshot values as explicit `revision`
and `book_token` query parameters. Missing guards or stale identity return 409;
reload and review the current book before retrying. Never obtain fresh guards
merely to submit a payload created for an earlier book.

Browse [all routes](#routes) or follow the examples in
[Python](#a-whole-book-from-python) and [JavaScript](#the-same-from-javascript).
On a running app, open `/docs` to try a request or `/openapi.json` to read the schema.
For field definitions, see [GenerateScriptRequest](../../app/routers/ruijerd_script_generation.py),
[GeneratePersonasRequest](../../app/rudeus_voice_schemas.py) and
[LibrarySaveRequest](../../app/routers/voice_library.py).

## Basics

- **Address:** `http://127.0.0.1:<port>`. Pinokio chooses the port; Docker uses 4200. The
  examples below use `http://127.0.0.1:4200`.
- [Enable authentication](#authentication) before you expose the app beyond your machine.
- **Background tasks:** long jobs start in the background. Poll
  `GET /api/status/<task>` until `running` is false, or `GET /api/status/eta` for the progress and
  time left of whatever is running. Check `task` before you display the
  estimate. The app can report a different job when several run at once.
  The fields `elapsed_seconds`, `eta_seconds` and `fraction` can be `null`
  until the app has enough data.

Task names you can poll (call `GET /api/status` to list all registered task names dynamically):

| task | started by |
|---|---|
| `script` / `batch_script` | generating one script / several |
| `review` / `batch_review` | reviewing one script / several |
| `nicknames` / `cast_list` | finding nicknames / building the cast list |
| `persona` | generating personas |
| `voices` | suggesting LoRA voices |
| `audio` | rendering audio |
| `audacity_export` / `chapter_export` / `m4b_export` | Audacity, chapter, and M4B exports |
| `readalong_sidecar` / `readaloud_epub` | read-along sidecar / EPUB 3 read-aloud builds |
| `drift_check` / `outlier_check` | Check Voices / acoustic outlier scan |
| `speaker_review` / `speech_verification` | speaker-label review / speech verification |
| `word_timing` | word timing and sentence-gap analysis |
| `report_explanation` | Explain this report |
| `llm_test` / `lmstudio_optimize` | Test Connection / LM Studio optimization |
| `lora_training` / `lora_test` | training / testing a voice adapter |
| `voice_design` | Voice Designer previews |
| `dataset_builder` | Dataset Builder batch generation |
| `preparer` / `batch_preparer` | the Preparer |
| `voicelab` | the Voice Lab pipeline |
| `benchmark` | the benchmark harness |

## Authentication

By default, the app listens on `127.0.0.1` without a password.
To enable HTTP Basic authentication, set a password in the server environment
before startup. Replace the example password. The username defaults to `alexandria`.

```bash
export ALEXANDRIA_AUTH_PASSWORD=your-secret
export ALEXANDRIA_AUTH_USERNAME=alexandria
```

Pass credentials with each request. The examples below show the same call
with curl, Python and JavaScript. The response omits API keys.

```bash
curl -u alexandria:your-secret http://localhost:4200/api/config
```

```python
import requests
requests.get("http://localhost:4200/api/config", auth=("alexandria", "your-secret"))
```

```javascript
fetch("http://localhost:4200/api/config", {headers: {Authorization: "Basic " + btoa("alexandria:your-secret")}})
```

## Requests from other sites

The app checks the host and origin even when authentication is off.

- An unknown domain in `Host` returns HTTP 400. The app accepts IP addresses,
  `localhost`, `*.localhost` and single names such as `mybox`.
- For POST, PUT, PATCH and DELETE, an unapproved origin returns HTTP 403.
  The app checks `Origin`, then `Referer` if `Origin` is absent.
  It accepts its own host, `localhost`, `*.localhost` (including Pinokio),
  loopback and private IP addresses, and origins in `CORS_ORIGINS`.
  Clients such as curl can omit both headers.

If you use another address, list the host you visit and the origin that calls the API.

```bash
export ALEXANDRIA_ALLOWED_HOSTS=audiobooks.example.com
export ALEXANDRIA_ALLOWED_ORIGINS=https://audiobooks.example.com
```

## Settings

```bash
# read the current settings (API keys are redacted)
curl http://127.0.0.1:4200/api/config

# the default prompt texts
curl http://127.0.0.1:4200/api/default_prompts

# save settings (send the full settings object you read above, with your changes)
curl -X POST http://127.0.0.1:4200/api/config \
  -H "Content-Type: application/json" \
  -d @config.json
```

## Script generation

```bash
# upload a book; it becomes the active book
curl -X POST http://127.0.0.1:4200/api/upload -F "file=@mybook.txt"

# generate a script from the active book (all fields optional)
curl -X POST http://127.0.0.1:4200/api/generate_script \
  -H "Content-Type: application/json" \
  -d '{"first_person_narrator": null, "strip_front_matter": true, "start_over": false}'

# follow its progress
curl http://127.0.0.1:4200/api/status/script
curl http://127.0.0.1:4200/api/status/eta

# review the script (a second model pass that fixes common mistakes)
curl -X POST http://127.0.0.1:4200/api/review_script
curl http://127.0.0.1:4200/api/status/review

# the current script
curl http://127.0.0.1:4200/api/annotated_script
```

`generate_script` uses the active book. Upload a book or choose an existing
upload with `POST /api/uploads/select`. Omit the file name from the generation request.

If another character tells an interlude or an extra chapter, name that section in
`pov_map`. Every other section keeps `first_person_narrator`:

```bash
# the sections of the book, counted from 0; is_candidate marks headings such as Interlude
curl http://127.0.0.1:4200/api/generate_script/pov_sections

curl -X POST http://127.0.0.1:4200/api/generate_script \
  -H "Content-Type: application/json" \
  -d '{"first_person_narrator": "ALICE", "pov_map": [{"chapter_index": 4, "pov_speaker": "TOBIN"}]}'
```

- Each entry has a `chapter_index` or a `char_offset` in the prepared text, and a
  `pov_speaker`. Use `null` for a section without a first-person narrator.
- An entry applies to the end of its chapter, or to the next entry.
- The book must name each `pov_speaker` at least three times.
- A `source` of `detected` gives way to an `explicit` entry for the same text.
- Send the same `strip_front_matter` value to both calls. It changes the count.

Wait for `script` to finish and check the result before you assign voices.
If you generate personas, wait for `persona` before rendering. Check the
`audio` task after rendering and again after merging, before downloading the MP3.

## Voices

Before each independent save example, read `/api/voice_config/snapshot` before
preparing the edits. Set the shell variables `REVISION` and `BOOK_TOKEN` to that
response's `revision` and `book_token`. A successful save changes the revision;
review a new snapshot before preparing another edit, never just to retry stale edits.

```bash
# the speakers and their current voice settings
curl http://127.0.0.1:4200/api/voices

# save voice settings
curl -X POST "http://127.0.0.1:4200/api/save_voice_config?revision=${REVISION:?Set originating revision}&book_token=${BOOK_TOKEN:?Set originating book token}" \
  -H "Content-Type: application/json" \
  -d '{
    "NARRATOR": {"type": "custom", "voice": "Ryan", "character_style": "calm, measured narration"},
    "ELENA":    {"type": "clone", "ref_audio": "designed_voices/previews/preview_123.wav", "ref_text": "Hello there."},
    "MARCUS":   {"type": "lora", "adapter_id": "dark_voice_123", "adapter_path": "lora_models/dark_voice_123", "character_style": "menacing undertone"},
    "SOLDIER":  {"type": "design", "description": "Young strong soldier"}
  }'
```

### Voice settings fields

| field | used by | meaning |
|---|---|---|
| `type` | all | `custom`, `builtin_lora`, `clone`, `lora`, `design` or `ensemble` |
| `voice` | custom | the built-in voice name (Aiden, Dylan, Eric, …) |
| `character_style` | `custom`, `builtin_lora`, `lora` | the identity anchor sent with every line |
| `style_timeline` | `custom`, `builtin_lora`, `lora` | change points: `{"from_index": N, "character_style": "..."}` |
| `seed` | all | random seed; `"-1"` for random |
| `ref_audio`, `ref_text` | clone | the reference audio and its exact transcript |
| `adapter_id`, `adapter_path` | `builtin_lora`, `lora` | adapter ID and path (`builtin_lora/<id>` for built-in, `lora_models/<id>` for trained) |
| `description` | design | the base voice description |
| `members` | ensemble | the speakers who speak together |
| `alias_of` | any | use another speaker's voice |

An alias:

```bash
curl -X POST "http://127.0.0.1:4200/api/save_voice_config?revision=${REVISION:?Set originating revision}&book_token=${BOOK_TOKEN:?Set originating book token}" \
  -H "Content-Type: application/json" \
  -d '{
    "ELENA":       {"type": "clone", "ref_audio": "designed_voices/previews/preview_123.wav", "ref_text": "Hello there."},
    "YOUNG ELENA": {"type": "clone", "alias_of": "ELENA"}
  }'
```

When audio is rendered, "YOUNG ELENA" uses ELENA's voice.

## Personas

```bash
# generate personas for characters that have no voice yet
curl -X POST http://127.0.0.1:4200/api/generate_personas \
  -H "Content-Type: application/json" \
  -d '{"new_only": true}'

# large casts: process speakers in batches
curl -X POST http://127.0.0.1:4200/api/generate_personas \
  -H "Content-Type: application/json" \
  -d '{"advanced": true, "batch_size": 40}'

curl http://127.0.0.1:4200/api/status/persona
curl -X POST http://127.0.0.1:4200/api/cancel_persona
```

Advanced persona generation includes settled character states. `GET /api/voice_config/snapshot` returns `voices[].persona_states`, each with a server-generated `version_id`, original source range, a `segment_sha256` fingerprint of that state's own segment, and `current` (whether the saved version is the persona of the state as the script now reads). Generated state personas live in `config[speaker].versions[version_id]` and carry `persona_state` provenance, which only generation and recovery set: a save may keep it but never introduce or change it, and ids of the form `state_<24 hex>` are reserved. `POST /api/voices/{speaker}/versions/{id}/select` refuses state versions; apply them on the voice timeline.

To regenerate one state, POST `/api/generate_personas` with `speaker`, `state_version` and the current snapshot's `book_token`; advanced processing is enabled automatically. A state request cannot combine an age override. POST `/api/persona/recover` accepts the same state selector/token for saving validated persona JSON and optionally resuming its preview.

Candidate creation/selection/favorite and approval/audit endpoints accept optional `version_id` and `book_token` fields to act on a state version. Candidate deletion accepts these as query parameters. State actions require the current token and validated source identity; omitted version selectors retain the legacy character-level behavior. `POST /api/suggest_voices` accepts `state_version`, `book_token` and exactly one character in `characters` to match using only that state's evidence/persona. Save/select those suggestions through the version-scoped candidate endpoints.

State-card form edits use the existing revision-guarded `/api/voice_config/save`, retaining the parent entry and its sibling versions. `/api/voices/{speaker}/version_timeline` remains an explicit application step; generated state versions must match their current script and an exact chunk boundary. Stale, missing, ambiguous or merged boundaries return a conflict rather than guessing a location.

An empty point list for an explicitly unconfigured speaker succeeds without saving when `expected_timeline_revision` matches the revision from `GET /api/voices/{speaker}/state_timeline`. Omitting the revision returns 422. A stale revision returns 409.

Both full-config save endpoints also reject invalid generated-state timeline boundaries and removal of an applied version. Ordinary edits that retain an existing stale timeline remain supported. Generic version saves must retain current generated provenance when overwriting a state ID; saving a new manual copy of the base does not copy generated-state provenance.


## Chunks and rendering

```bash
# all chunks
curl http://127.0.0.1:4200/api/chunks

# edit a chunk (any of text, instruct, speaker, pause_after)
curl -X POST http://127.0.0.1:4200/api/chunks/5 \
  -H "Content-Type: application/json" \
  -d '{"text": "Updated dialogue", "instruct": "Excited, bright energy."}'

# render one chunk
curl -X POST http://127.0.0.1:4200/api/chunks/5/generate

# render several: batched (the fast path used with local TTS)
curl -X POST http://127.0.0.1:4200/api/generate_batch_fast \
  -H "Content-Type: application/json" \
  -d '{"indices": [0, 1, 2, 3, 4]}'

# render several: one request per line, in parallel
curl -X POST http://127.0.0.1:4200/api/generate_batch \
  -H "Content-Type: application/json" \
  -d '{"indices": [0, 1, 2, 3, 4]}'

curl http://127.0.0.1:4200/api/status/audio

# merge into the finished audiobook
curl -X POST http://127.0.0.1:4200/api/merge
```

## Saved scripts

```bash
curl http://127.0.0.1:4200/api/scripts

curl -X POST http://127.0.0.1:4200/api/scripts/save \
  -H "Content-Type: application/json" -d '{"name": "my-novel"}'

curl -X POST http://127.0.0.1:4200/api/scripts/load \
  -H "Content-Type: application/json" -d '{"name": "my-novel"}'

# read-only: an interrupted save or switch, set-aside evidence, and the
# recovery commands (the app shows the same summary in Workspace)
curl http://127.0.0.1:4200/api/book/recovery
```

`GET /api/book/recovery` changes nothing. It reports `status` (`clean`, `pending`,
`migration_required` or `unreadable`), the journal phase, whether another operation holds
the book lock, the set-aside folders and their receipt state, crash leftovers as counts and
bytes, and the commands to run in order. See [Interrupted book saves and
switches](../../docs/guides/BOOK_SWITCH_RECOVERY.md).

## Voice Designer

```bash
# preview a voice from a description
curl -X POST http://127.0.0.1:4200/api/voice_design/preview \
  -H "Content-Type: application/json" \
  -d '{"description": "A warm, deep male voice with a calm and steady tone", "sample_text": "Hello, how are you?"}'

# save a preview as a designed voice
curl -X POST http://127.0.0.1:4200/api/voice_design/save \
  -H "Content-Type: application/json" \
  -d '{"name": "warm_narrator", "description": "A warm, deep male voice with a calm and steady tone", "sample_text": "Hello, how are you?", "preview_file": "preview_123.wav"}'

curl http://127.0.0.1:4200/api/voice_design/list
curl -X DELETE http://127.0.0.1:4200/api/voice_design/<voice_id>
```

## Voice (LoRA) training

```bash
# upload a dataset: a ZIP of WAV files plus metadata.jsonl
curl -X POST http://127.0.0.1:4200/api/lora/upload_dataset -F "file=@dataset.zip"

curl http://127.0.0.1:4200/api/lora/datasets
curl -X DELETE http://127.0.0.1:4200/api/lora/datasets/<dataset_id>

# train (the values shown are the defaults; see the Training guide before changing lr)
curl -X POST http://127.0.0.1:4200/api/lora/train \
  -H "Content-Type: application/json" \
  -d '{
    "name": "soldier_voice",
    "dataset_id": "gruff_soldier",
    "epochs": 5,
    "lr": 1e-6,
    "lora_r": 32,
    "lora_alpha": 128,
    "batch_size": 1,
    "gradient_accumulation_steps": 8,
    "language": "english"
  }'

curl http://127.0.0.1:4200/api/status/lora_training
curl http://127.0.0.1:4200/api/lora/models

# test a trained adapter
curl -X POST http://127.0.0.1:4200/api/lora/test \
  -H "Content-Type: application/json" \
  -d '{"adapter_id": "soldier_voice_1234567890", "text": "Moving to position.", "instruct": "Tense, whispering."}'

curl -X DELETE http://127.0.0.1:4200/api/lora/models/<adapter_id>
```

Do not raise `lr` to 5e-6: voices trained at that rate never stop talking. See the
[Training guide](Training-Guide.md).

## Dataset Builder

```bash
curl http://127.0.0.1:4200/api/dataset_builder/list

curl -X POST http://127.0.0.1:4200/api/dataset_builder/create \
  -H "Content-Type: application/json" -d '{"name": "my_voice_dataset"}'

# the description and global seed
curl -X POST http://127.0.0.1:4200/api/dataset_builder/update_meta \
  -H "Content-Type: application/json" \
  -d '{"name": "my_voice_dataset", "description": "A warm male narrator", "global_seed": "42"}'

# the sample rows
curl -X POST http://127.0.0.1:4200/api/dataset_builder/update_rows \
  -H "Content-Type: application/json" \
  -d '{"name": "my_voice_dataset", "rows": [{"text": "Hello world.", "emotion": "cheerful"}]}'

# render one sample
curl -X POST http://127.0.0.1:4200/api/dataset_builder/generate_sample \
  -H "Content-Type: application/json" \
  -d '{"dataset_name": "my_voice_dataset", "sample_index": 0, "description": "A warm male voice, cheerful", "text": "Hello world.", "seed": -1}'

# For rows that already exist, generation speaks the saved row text and the project's
# current root description/global seed; the fields below only create rows on first run.
# render several samples in the background
curl -X POST http://127.0.0.1:4200/api/dataset_builder/generate_batch \
  -H "Content-Type: application/json" \
  -d '{"name": "my_voice_dataset", "description": "A warm male voice", "samples": [{"text": "Hello.", "emotion": "cheerful"}]}'

curl http://127.0.0.1:4200/api/dataset_builder/status/my_voice_dataset
curl -X POST http://127.0.0.1:4200/api/dataset_builder/cancel

# save as a training dataset; ref_index picks the reference sample
curl -X POST http://127.0.0.1:4200/api/dataset_builder/save \
  -H "Content-Type: application/json" -d '{"name": "my_voice_dataset", "ref_index": 0}'

curl -X DELETE http://127.0.0.1:4200/api/dataset_builder/my_voice_dataset
```

## Downloads and export

```bash
# the merged audiobook
curl http://127.0.0.1:4200/api/audiobook --output audiobook.mp3

# Audacity: start the export, wait, then download the zip
curl -X POST http://127.0.0.1:4200/api/export_audacity
curl http://127.0.0.1:4200/api/status/audacity_export
curl http://127.0.0.1:4200/api/export_audacity --output audacity_export.zip
```

## A whole book, from Python

```python
import requests, time

BASE = "http://127.0.0.1:4200"

def wait_for(task):
    while requests.get(f"{BASE}/api/status/{task}").json().get("running"):
        time.sleep(5)

with open("mybook.txt", "rb") as f:
    requests.post(f"{BASE}/api/upload", files={"file": f})
requests.post(f"{BASE}/api/generate_script", json={})
wait_for("script")

snapshot_response = requests.get(f"{BASE}/api/voice_config/snapshot")
snapshot_response.raise_for_status()
snapshot = snapshot_response.json()
save_response = requests.post(f"{BASE}/api/save_voice_config", params={
    "revision": snapshot["revision"], "book_token": snapshot["book_token"],
}, json={
    "NARRATOR": {"type": "custom", "voice": "Ryan", "character_style": "calm narrator"},
    "HERO": {"type": "lora", "adapter_id": "hero_voice_123", "adapter_path": "lora_models/hero_voice_123"},
})
save_response.raise_for_status()

chunks = requests.get(f"{BASE}/api/chunks").json()
requests.post(f"{BASE}/api/generate_batch_fast", json={"indices": [c["id"] for c in chunks]})
wait_for("audio")

integrity = requests.get(f"{BASE}/api/editor/integrity")
integrity.raise_for_status()
integrity = integrity.json()
if integrity['status'] != 'verified':
    print(integrity)  # inspect differences or the unavailable-source reason
    if input('Continue without a verified source match? [yes/no] ') != 'yes':
        raise SystemExit('Merge declined')
response = requests.post(f"{BASE}/api/merge", json={
    'integrity_confirmation': integrity['snapshot']
})
response.raise_for_status()  # changed source/book/chunks require a fresh check
wait_for("audio")
with open("audiobook.mp3", "wb") as f:
    f.write(requests.get(f"{BASE}/api/audiobook").content)
```

## The same, from JavaScript

```javascript
const BASE = "http://127.0.0.1:4200";

async function waitFor(task) {
  while ((await (await fetch(`${BASE}/api/status/${task}`)).json()).running) {
    await new Promise(r => setTimeout(r, 5000));
  }
}

const form = new FormData();
form.append("file", fileInput.files[0]);
await fetch(`${BASE}/api/upload`, { method: "POST", body: form });
await fetch(`${BASE}/api/generate_script`, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: "{}"
});
await waitFor("script");

const snapshotResponse = await fetch(`${BASE}/api/voice_config/snapshot`);
if (!snapshotResponse.ok) { throw new Error('Voice snapshot failed'); }
const snapshot = await snapshotResponse.json();
const guards = new URLSearchParams({ revision: snapshot.revision, book_token: snapshot.book_token });
const saveResponse = await fetch(`${BASE}/api/save_voice_config?${guards}`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ NARRATOR: { type: "custom", voice: "Ryan", character_style: "calm" } })
});
if (!saveResponse.ok) { throw new Error('Voice save refused; review the current book before retrying'); }

const chunks = await (await fetch(`${BASE}/api/chunks`)).json();
await fetch(`${BASE}/api/generate_batch_fast`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ indices: chunks.map(c => c.id) })
});
await waitFor("audio");

const integrityResponse = await fetch(`${BASE}/api/editor/integrity`);
if (!integrityResponse.ok) { throw new Error('Source check failed'); }
const integrity = await integrityResponse.json();
if (integrity.status !== 'verified') {
  console.log(integrity); // inspect differences or the unavailable-source reason
  if (!window.confirm('Continue without a verified source match?')) {
    throw new Error('Merge declined');
  }
}
const mergeResponse = await fetch(`${BASE}/api/merge`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ integrity_confirmation: integrity.snapshot })
});
if (!mergeResponse.ok) { throw new Error('Merge refused; check the current snapshot again'); }
```

`POST /api/merge` accepts a bodyless request only when the current editor text
matches the selected original source. Differences or unavailable provenance
return HTTP 409. Inspect `GET /api/editor/integrity` and explicitly confirm its
current `snapshot` to proceed; the server rechecks it before exporting. A saved
script-JSON book without its original source remains unavailable and requires
confirmation on each merge. This check compares text, not the words in WAVs.


### Optional generated speech verification

Save `tts.speech_verification: {"enabled": true}` through the configuration API
to check subsequent generated takes. It defaults to off. Initial coverage is
English mono audio using a cached Linux CPU whisper.cpp Small.en runtime and
a distinct Large-v3 checkpoint for stronger confirmation. Nothing downloads
automatically. Missing resources, unsupported inputs and finite evidence limits
produce explicit unavailable results. Checks add CPU time and RAM; ASR and
short-line acoustic evidence still need listening review.

The check compares the finished encoded take with the exact text observed at
the synthesis API, including pronunciation substitutions. A confirmed material
missing or extra passage rejects the new attempt while preserving the prior
selected take. Other discrepancies remain review evidence. Authored repetitions
and ambiguous numerical/pronunciation regions are retained.

`GET /api/chunks` and `/api/chunks/status` expose bounded `speech_verification`
metadata only when the input, UID, book and selected take still match. A quick
file-version check hides replaced or missing audio without hashing/decoding a
whole book. `speech_verification_failure` describes a rejected attempt separately
from the selected take. `/api/chunks/quality` exposes speech review categories.
An incomplete or unavailable recheck is recorded in `speech_verification_recheck`
without erasing completed evidence for the unchanged selected take.
These reads do not start a check. The Editor inspector shows the exact input,
counts, diagnostic excerpts, costs, verifier identities and any abbreviation.

To recheck one saved take, send `POST /api/chunks/{index}/speech_verification`
with `expected_book_token`, `expected_uid` and `expected_audio_revision` from
the current chunk snapshot. The take must have a current recorded synthesis
input and finished-audio hash; older or unproven takes require regeneration with
checks enabled. The CPU task hashes the selected audio, runs fresh bounded
verification, and conditionally saves the result only if the book, row, inputs,
take and bytes remain unchanged. It returns a compact `receipt` and a bounded
fresh `report`. Rechecking retains the selected audio even when it finds a
content defect. No separate historical report cache is created.

Use `POST /api/speech_verification/cancel` to request cancellation and
`GET /api/status/speech_verification` to inspect task state. The claim remains
owned until provider descendants and private scratch have been cleaned up,
including after the initiating HTTP request disconnects. CPU ASR shares one
close-owned private lease with word timing, so a busy provider reports unavailable.

Editor Undo uses the `undo_token` returned by `DELETE /api/chunks/{index}`.
Send that token, the returned `deleted` object as `chunk`, and the original
`at_index` to `POST /api/chunks/restore` within 1,800 seconds (30 minutes). A receipt can restore
only its original deletion in the same active book generation, once; stale,
modified or repeated requests return 409.

Batch upload callers can use `POST /api/upload?select_active=false` to store a
source without changing the active book. Ordinary uploads select it by default.

DELETE `/api/voices/{speaker}/versions/{version_id}?book_token=...` removes only the saved version. It requires current book/source identity and refuses an active version or one referenced by the applied timeline. Audio files, base settings and sibling versions are retained.

## HTTP operations

Find the method and path below, then open `/docs` on your server to see
the fields and response for that operation.

<!-- api-reference-start -->
### Routes

369 API operations across 29 router modules. Generated from `app/api_contract/routes.json` and the route docstrings in `app/routers/` by `app/update_readme_api_reference.py`. Run it after changing a route. The table excludes static mounts and framework routes (`/openapi.json`, `/docs`, `/redoc`).

#### System, config and status (`app/routers/system.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/tts/diagnostics` | Read bounded operational observations without initializing a model. |
| `POST` | `/api/tts/external-capabilities` | get tts external capabilities |
| `GET` | `/api/tts/external-clone-delivery` | The editor's clone delivery state for the saved server pool. It reads the |
| `POST` | `/api/prompts/attribution_preview` | The exact system message and user message pass 2 would send for one |
| `GET` | `/api/runs` | get run history |
| `GET` | `/api/runs/{run_id}` | get run history entry |
| `GET` | `/api/status/version` | Current checkout/build identity, including observed uncommitted edits. |
| `GET` | `/api/system/stats` | Return GPU memory, disk, and basic hardware statistics. |
| `GET` | `/api/status/eta` | Return progress/ETA for the most relevant currently-running task, if any. |
| `GET` | `/api/lmstudio/status` | Report whether the loaded model is using ideal settings (VRAM-safe |
| `POST` | `/api/logs/browser-failure` | record browser failure |
| `POST` | `/api/lmstudio/optimize` | Toggle the loaded model between VRAM-safe/best settings and LM Studio's |
| `POST` | `/api/llm/models` | The model ids the endpoint advertises (OpenAI-compatible /models), so the |
| `POST` | `/api/llm/test` | Test LLM connectivity. Uses the posted profile if given (so the Setup tab |
| `GET` | `/` | read index |
| `GET` | `/favicon.ico` | read favicon |
| `GET` | `/api/config` | get config |
| `GET` | `/api/default_prompts` | get default prompts |
| `POST` | `/api/config/preview` | Compare supported saved settings with the normalized Save proposal. |
| `POST` | `/api/config` | save config |
| `POST` | `/api/tts/recovery/clear` | clear synthesis recovery |

#### Script source uploads and previews (`app/routers/ruijerd_script_uploads.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/uploads` | list reusable uploads |
| `POST` | `/api/uploads/select` | select existing upload |
| `GET` | `/api/script/ingest-status` | get script ingest status |
| `GET` | `/api/single-narrator/source-preview` | get single narrator source preview |
| `GET` | `/api/uploads/docx-retained` | get docx retained uploads |
| `GET` | `/api/uploads/epub-retained` | get epub retained uploads |
| `POST` | `/api/upload` | upload file |

#### Calibre OPDS import (`app/routers/ruijerd_script_calibre.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/calibre/config` | get calibre config |
| `POST` | `/api/calibre/config` | save calibre config |
| `POST` | `/api/calibre/browse-root` | calibre browse root |
| `POST` | `/api/calibre/browse-next` | calibre browse next |
| `GET` | `/api/calibre/preview` | calibre preview |
| `POST` | `/api/calibre/review/approve` | calibre review approve |
| `POST` | `/api/calibre/capture` | calibre capture |
| `GET` | `/api/calibre/capture/status` | calibre capture status |
| `POST` | `/api/calibre/capture/cancel` | calibre capture cancel |
| `POST` | `/api/calibre/capture/discard` | calibre capture discard |
| `POST` | `/api/calibre/import` | calibre import |

#### Script generation (`app/routers/ruijerd_script_generation.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/generate_script/bracket_roles` | get bracket roles endpoint |
| `POST` | `/api/generate_script/bracket_roles` | save bracket roles endpoint |
| `GET` | `/api/generate_script/pov_sections` | List the sections of the active book that a pov_map can name. |
| `POST` | `/api/generate_script/preflight` | book preflight |
| `GET` | `/api/generate_script/preflight/{job_id}` | book preflight status |
| `POST` | `/api/generate_script/preflight/{job_id}/cancel` | book preflight cancel |
| `POST` | `/api/generate_script/snapshot` | Save the finished part of the running generation to the library |
| `POST` | `/api/generate_script` | generate script |
| `GET` | `/api/generate_script/recovery` | Return metadata by default; opt in to the validated failed-unit detail. |
| `GET` | `/api/generate_script/recovery/detail` | The failed chunk in full: attempts, source, prompt, retry profile. |
| `POST` | `/api/generate_script/inject` | Manual output injection (#522 s4.4): a pasted [{type, text}] |
| `POST` | `/api/generate_script/skip` | 'Skip' that loses nothing. Pass 1: the chunk goes in split only at its |
| `POST` | `/api/generate_script/retry` | Resume the current failed three-pass run from its durable checkpoint. |
| `POST` | `/api/generate_script/cancel` | generate script cancel |
| `POST` | `/api/generate_script/pause` | generate script pause |
| `POST` | `/api/generate_script/resume` | generate script resume |

#### Script review, aliases and cast list (`app/routers/ruijerd_script_review.py`)

| method | path | what it does |
|---|---|---|
| `POST` | `/api/review_script` | Review the current annotated script. Accepts empty POST or JSON body. |
| `POST` | `/api/review_script_contextual` | review script contextual |
| `POST` | `/api/review_script/cancel` | review script cancel |
| `POST` | `/api/review_script/pause` | review script pause |
| `POST` | `/api/review_script/resume` | review script resume |
| `POST` | `/api/find_nicknames` | Scan the working script for character nicknames/aliases and write character_aliases.json. |
| `POST` | `/api/find_nicknames/cancel` | find nicknames cancel |
| `POST` | `/api/find_nicknames/pause` | find nicknames pause |
| `POST` | `/api/find_nicknames/resume` | find nicknames resume |
| `GET` | `/api/character_aliases` | Return the current alias map { alias: canonical }. |
| `POST` | `/api/character_aliases` | Overwrite the alias map (lets the user correct discovered nicknames before review). |
| `POST` | `/api/cast_list/build` | Ask the model for everyone who speaks in the selected book, unnamed people |
| `POST` | `/api/cast_list/cancel` | cast list cancel |
| `GET` | `/api/cast_list` | Return the selected book's cast list, or {"cast": null} if absent. |
| `POST` | `/api/cast_list` | Save a hand-edited cast list that passes generation validation. |
| `DELETE` | `/api/cast_list` | delete cast list |
| `POST` | `/api/review_script/batch/start` | Review multiple saved scripts from the Scripts library, in place. |
| `POST` | `/api/review_script/batch/cancel` | review script batch cancel |
| `POST` | `/api/review_script/batch/pause` | review script batch pause |
| `POST` | `/api/review_script/batch/resume` | review script batch resume |

#### Script generation batch (`app/routers/ruijerd_script_batch.py`)

| method | path | what it does |
|---|---|---|
| `POST` | `/api/generate_script/batch/preflight` | generate script batch preflight |
| `POST` | `/api/generate_script/batch/start` | Process multiple text/EPUB files through three_pass_generate.py, the same command single-book generation runs (build_generate_script_command). |
| `POST` | `/api/generate_script/batch/cancel` | generate script batch cancel |
| `POST` | `/api/generate_script/batch/pause` | generate script batch pause |
| `POST` | `/api/generate_script/batch/resume` | generate script batch resume |

#### Annotated script, status and delivery review (`app/routers/ruijerd_script_status.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/annotated_script` | Return the current working annotated_script.json. |
| `GET` | `/api/annotated_script/diff` | get annotated script diff |
| `GET` | `/api/status` | Discover registered tasks without serializing logs or live process handles. |
| `GET` | `/api/status/{task_name}` | get status |
| `GET` | `/api/manual_llm/pending` | The prompt to copy for the request the run is waiting on (issue #593). |
| `POST` | `/api/manual_llm/response` | The user's (or their script's) answer to the pending request. Whether |
| `GET` | `/api/logs/{task_name}` | Serve the complete on-disk log for a task (the in-memory status only keeps a |
| `GET` | `/api/annotated_script/delivery_review` | get delivery review |
| `POST` | `/api/annotated_script/delivery_review/retry` | retry delivery review |
| `POST` | `/api/annotated_script/delivery_review/cancel` | cancel delivery review |
| `GET` | `/api/annotated_script/delivery_review/status/{claim_id}` | get delivery retry status |

#### Speaker review (`app/routers/speaker_review.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/speaker_review/options` | options |
| `POST` | `/api/speaker_review/preview` | preview |
| `POST` | `/api/speaker_review/start` | start |
| `GET` | `/api/speaker_review/{run_id}` | get run |
| `POST` | `/api/speaker_review/{run_id}/cancel` | cancel |
| `POST` | `/api/speaker_review/{run_id}/apply` | apply |

#### Character roster (`app/routers/character_roster.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/character_roster` | get character roster |
| `GET` | `/api/character_roster/source` | get character source |
| `POST` | `/api/character_roster/preview` | preview character roster |
| `POST` | `/api/character_roster/source` | find character source |
| `POST` | `/api/character_roster/apply` | approve character roster |
| `GET` | `/api/character_roster/undo` | get character undo |
| `POST` | `/api/character_roster/undo` | undo character roster |
| `POST` | `/api/character_roster/discard_undo` | discard character undo |

#### Voices, personas, aliases (`app/routers/voices.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/voices` | get voices |
| `POST` | `/api/voices/{speaker}/versions` | save voice version |
| `DELETE` | `/api/voices/{speaker}/versions/{version_id}` | remove voice version |
| `POST` | `/api/voices/{speaker}/versions/{version_id}/select` | select voice version |
| `POST` | `/api/voices/{speaker}/candidates` | add voice candidate |
| `POST` | `/api/voices/{speaker}/candidates/{candidate_id}/select` | select voice candidate |
| `DELETE` | `/api/voices/{speaker}/candidates/{candidate_id}` | delete voice candidate |
| `POST` | `/api/voices/{speaker}/candidates/{candidate_id}/favorite` | favorite voice candidate |
| `POST` | `/api/narrator/strategy` | save narrator strategy |
| `POST` | `/api/narrator/preview` | preview narrator |
| `POST` | `/api/voices/{speaker}/style_timeline` | Set the character's style from the chosen line onward, or clear it with an empty style. |
| `GET` | `/api/voices/{speaker}/design_lines` | The speaker's or state's lines for the card design picker, in-range first (#1232). |
| `GET` | `/api/voices/{speaker}/state_timeline` | The suggested voice timeline for a character whose settled gender/age |
| `POST` | `/api/voices/{speaker}/version_timeline` | Apply a character's voice timeline. Every version must exist. |
| `DELETE` | `/api/voices/{speaker}/version_timeline` | Clear a voice timeline using the required timeline revision from the State snapshot. |
| `POST` | `/api/voices/{speaker}/delivery_lines` | Assign a clone voice's delivery clip to lines, or clear lines (clip null). |
| `POST` | `/api/voices/{speaker}/delivery_clips/{clip}` | Register an existing clip file for a clone voice (or one of its versions). |
| `POST` | `/api/voices/{speaker}/delivery_clips/{clip}/preview` | Render a delivery clip from the voice's own design, through the Designer's preview worker. |
| `POST` | `/api/voices/{speaker}/delivery_clips/{clip}/freeze` | Keep a delivery preview as this voice's clip. CPU only. |
| `DELETE` | `/api/voices/{speaker}/delivery_clips/{clip}` | Unbind a clip from a voice or version. Never deletes a file. |
| `DELETE` | `/api/voices/{speaker}/style_timeline/{from_index}` | Remove a style change by live index or by its exact saved badge identity. |
| `POST` | `/api/voices/{speaker}/approval` | Set persona and voice approval independently for a character. |
| `POST` | `/api/voices/{speaker}/persona-voice-audit` | Allow a user to correct the provenance note for an assignment. |
| `POST` | `/api/generate_personas` | Generate LLM-derived voice persona descriptions and VoiceDesign previews. |
| `GET` | `/api/persona/steps` | List the personas and voice descriptions that the separate persona parts saved for the active book. |
| `POST` | `/api/persona/steps` | Save an edited voice description, which the voices part of an advanced persona run then uses. |
| `POST` | `/api/cancel_persona` | cancel persona |
| `POST` | `/api/persona/recover` | Validate and save one externally generated persona without rerunning the batch. |
| `POST` | `/api/save_voice_config` | Accept legacy raw maps only with explicitly supplied snapshot query guards. |
| `GET` | `/api/voice_config/snapshot` | get guarded voice snapshot |
| `POST` | `/api/voice_config/save` | save guarded voice config |
| `POST` | `/api/voice_config/single-voice-preview` | preview single voice |
| `POST` | `/api/voice_config/seed_unseeded` | apply voice seed repair |
| `POST` | `/api/suggest_voices` | Suggest the best-matching downloaded LoRA voice for each character based on |
| `POST` | `/api/suggest_voices/apply` | apply voice suggestion |
| `POST` | `/api/suggest_voices/apply_bulk` | apply voice suggestions bulk |

#### Chunks, rendering, merge and export (`app/routers/editor.py`)

| method | path | what it does |
|---|---|---|
| `POST` | `/api/chunks/{index}/word_timing` | create chunk word timing |
| `GET` | `/api/chunks/{index}/word_timing/audio` | get word timing audio |
| `GET` | `/api/take_history_policy` | get take history policy endpoint |
| `POST` | `/api/take_history_policy` | change take history policy endpoint |
| `POST` | `/api/chunks/{index}/take_restore` | restore take snapshot |
| `POST` | `/api/chunks/{index}/take_snapshots` | save take snapshot |
| `GET` | `/api/take_snapshots` | list take snapshots |
| `POST` | `/api/take_snapshots/action` | change take snapshot |
| `GET` | `/api/take_snapshots/{version}/audio` | audition take snapshot |
| `POST` | `/api/word_timing/cancel` | cancel word timing |
| `POST` | `/api/chunks/{index}/speech_verification` | recheck chunk speech |
| `POST` | `/api/speech_verification/cancel` | cancel speech verification |
| `GET` | `/api/chunks/repair_options` | get audio repair options endpoint |
| `POST` | `/api/chunks/repair_preview` | get audio repair preview endpoint |
| `GET` | `/api/audiobook` | get audiobook |
| `HEAD` | `/api/audiobook` | get audiobook |
| `GET` | `/api/chunks/playback_plan` | get playback plan |
| `GET` | `/api/chunks/playback_gap` | get playback gap |
| `GET` | `/api/chunks` | get chunks |
| `GET` | `/api/audio/estimate` | get audio estimate |
| `GET` | `/api/chunks/status` | get chunk status snapshot |
| `GET` | `/api/chunks/quality` | get editor quality |
| `POST` | `/api/chunks/quality/dismiss-pronunciation-losses` | dismiss pronunciation losses |
| `GET` | `/api/chunks/{index}/gap_suggestion` | get gap suggestion endpoint |
| `POST` | `/api/chunks/{index}/gap_suggestion` | apply gap suggestion endpoint |
| `POST` | `/api/chunks/restore` | Re-insert a previously deleted chunk at a specific index. |
| `POST` | `/api/chunks/drift_check` | Score done chunks against their speaker's reference voice (ECAPA cosine, |
| `POST` | `/api/chunks/outlier_check` | outlier check endpoint |
| `POST` | `/api/chunks/outlier_check/cancel` | cancel outlier check |
| `POST` | `/api/chunks/{index}` | update chunk |
| `POST` | `/api/chunks/{index}/insert` | Insert an empty chunk after the given index. |
| `POST` | `/api/chunks/{index}/narration-markup/preview` | preview narration markup |
| `POST` | `/api/chunks/{index}/narration-markup/apply` | apply narration markup |
| `DELETE` | `/api/chunks/{index}` | Delete a chunk at the given index. |
| `POST` | `/api/chunks/{index}/generate` | generate chunk endpoint |
| `GET` | `/api/editor/integrity` | get editor integrity |
| `GET` | `/api/export_quality` | get export quality |
| `GET` | `/api/export_mastering` | get export mastering |

#### Audiobookshelf delivery (`app/routers/ariel_abs.py`)

| method | path | what it does |
|---|---|---|
| `POST` | `/api/abs/config` | save abs config |
| `GET` | `/api/abs/config` | get abs config |
| `GET` | `/api/abs/libraries` | list abs libraries |
| `POST` | `/api/abs/preview` | preview abs send |
| `POST` | `/api/abs/send` | send abs export |
| `GET` | `/api/abs/deliveries` | list abs deliveries |
| `POST` | `/api/abs/reconcile` | reconcile abs delivery |
| `POST` | `/api/abs/discard` | discard abs delivery |
| `GET` | `/api/abs/progress` | get abs progress |
| `POST` | `/api/abs/cancel` | cancel abs send |

#### Audio merge, M4B and chapter exports (`app/routers/ariel_exports.py`)

| method | path | what it does |
|---|---|---|
| `POST` | `/api/merge` | merge audio endpoint |
| `POST` | `/api/export_audacity` | export audacity endpoint |
| `GET` | `/api/export_zip` | export zip |
| `GET` | `/api/export_audacity` | get audacity export |
| `GET` | `/api/m4b_publication` | preview m4b publication |
| `GET` | `/api/m4b_cover/preview` | preview uploaded m4b cover |
| `POST` | `/api/m4b_publication/resolve` | resolve m4b publication |
| `POST` | `/api/merge_m4b` | merge m4b endpoint |
| `POST` | `/api/merge_m4b/cancel` | cancel m4b export |
| `POST` | `/api/export_chapters` | Write chapters as separate MP3/WAV files (CPU only, no GPU lock). |
| `POST` | `/api/export_chapters/cancel` | cancel chapter export |
| `GET` | `/api/export_chapters/preview` | The selected filenames an export would write after existing-file reuse. |
| `GET` | `/api/chapter_exports` | list chapter exports |
| `GET` | `/api/chapter_exports/file/{name}` | download chapter |
| `GET` | `/api/chapter_exports/zip` | download chapters zip |

#### Read-along sidecar and read-aloud EPUB (`app/routers/ariel_readalong.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/readaloud_epub/capability` | Bounded, non-inference timing capability + effective policy. |
| `POST` | `/api/readalong/sidecar` | build readalong sidecar endpoint |
| `POST` | `/api/readalong/sidecar/cancel` | cancel readalong sidecar |
| `GET` | `/api/readalong/sidecar` | download readalong sidecar |
| `GET` | `/api/readalong/sidecar/audio` | download readalong sidecar audio |
| `GET` | `/api/readalong/player` | download readalong player |
| `POST` | `/api/readaloud_epub` | build readaloud epub endpoint |
| `POST` | `/api/readaloud_epub/cancel` | cancel readaloud epub |
| `GET` | `/api/readaloud_epub` | download readaloud epub |
| `GET` | `/api/readaloud_epub/audio` | download readaloud epub audio |

#### Batch generation and M4B cover (`app/routers/ariel_batch_audio.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/audiobook_m4b` | get audiobook m4b |
| `POST` | `/api/m4b_cover` | Upload a cover image for M4B export. |
| `DELETE` | `/api/m4b_cover` | Remove the uploaded cover image. |
| `POST` | `/api/generate_batch` | Generate multiple chunks in parallel using configured worker count. |
| `POST` | `/api/generate_batch_fast` | Render chunks in batches using saved voice seeds unless a batch seed overrides them. |
| `POST` | `/api/cancel_audio` | cancel audio |

#### Reports and review checkpoints (`app/routers/ariel_reports.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/reports` | list reports |
| `GET` | `/api/reports/{filename}` | get report |
| `POST` | `/api/reports/{filename}/explain` | explain report |
| `POST` | `/api/reports/explanation/cancel` | cancel report explanation |
| `GET` | `/api/review/checkpoints` | List saved review checkpoints (what's done + where a re-run resumes), plus |

#### Sound design (`app/routers/sound_design.py`)

| method | path | what it does |
|---|---|---|
| `POST` | `/api/sound_design/assets/import` | import sound asset |
| `GET` | `/api/sound_design/assets` | list sound assets |
| `POST` | `/api/sound_design/assets/{asset_id}/purge_incomplete` | purge incomplete sound asset |
| `GET` | `/api/sound_design/assets/{asset_id}/audition` | audition sound asset |
| `GET` | `/api/sound_design/cues` | get sound design cues |
| `GET` | `/api/sound_design/cues/anchor` | get sound design cue anchor |
| `POST` | `/api/sound_design/cues/revise` | revise sound design cue |
| `POST` | `/api/sound_design/cues/select` | select sound design cue |
| `POST` | `/api/sound_design/candidates/render` | render sound candidate |
| `GET` | `/api/sound_design/candidates/{stage}/audition` | audition sound candidate |
| `POST` | `/api/sound_design/candidates/{stage}/approve` | approve sound candidate |
| `GET` | `/api/sound_design/candidates` | get sound candidates |
| `POST` | `/api/sound_design/candidates/{stage}/discard` | discard sound candidate endpoint |
| `POST` | `/api/sound_design/candidates/{stage}/source_review` | get sound source review endpoint |
| `POST` | `/api/sound_design/candidates/{stage}/deliver` | deliver sound candidate |
| `GET` | `/api/sound_design/delivery/{format_name}/download` | download sound delivery |
| `GET` | `/api/sound_design/renditions` | list sound renditions |
| `POST` | `/api/sound_design/renditions/record` | record sound rendition |
| `POST` | `/api/sound_design/renditions/keep` | keep sound rendition |
| `POST` | `/api/sound_design/renditions/consume` | consume sound rendition |
| `POST` | `/api/sound_design/renditions/cleanup_preview` | preview sound rendition cleanup |
| `POST` | `/api/sound_design/renditions/cleanup` | cleanup sound renditions |

#### Pronunciation panel (`app/routers/pronunciation_panel.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/pronunciation` | get pronunciation endpoint |
| `POST` | `/api/pronunciation/save` | save pronunciation endpoint |
| `POST` | `/api/pronunciation/preview` | get pronunciation preview endpoint |
| `POST` | `/api/pronunciation/audition` | generate pronunciation audition endpoint |
| `POST` | `/api/pronunciation/occurrences` | get occurrence editor endpoint |
| `POST` | `/api/pronunciation/occurrences/candidates` | get occurrence candidates endpoint |
| `POST` | `/api/pronunciation/occurrences/preview` | get occurrence preview endpoint |
| `POST` | `/api/pronunciation/occurrences/homographs` | get homograph candidates endpoint |
| `POST` | `/api/pronunciation/occurrences/save` | save occurrence rules endpoint |
| `GET` | `/api/pronunciation/date_order` | get date order endpoint |
| `POST` | `/api/pronunciation/date_order` | save date order endpoint |

#### Saved scripts (`app/routers/scripts_library.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/scripts` | List saved scripts without blocking the FastAPI event loop on disk I/O. |
| `GET` | `/api/workspace` | Summarize selected-book progress without initializing chunks or generating audio. |
| `GET` | `/api/book/recovery` | Read-only: an interrupted book switch, set-aside evidence, and the commands that help (#1660). |
| `POST` | `/api/collection/overview` | Project script/review/voice/render/export state for selected saved books. |
| `POST` | `/api/scripts/save` | Save the current annotated_script.json (and voice_config.json) under a name. |
| `POST` | `/api/scripts/load` | Load a saved script, replacing the current annotated_script.json and chunks. |
| `POST` | `/api/scripts/{name}/preflight` | Audit a saved script and optional uploaded source without changing either. |
| `POST` | `/api/scripts/{name}/repair/deterministic/preview` | Preview only source-proven Unicode and adjacent-duplicate repairs. |
| `POST` | `/api/scripts/{name}/repair/deterministic/apply` | Apply an unchanged preview, preserving the original in a timestamped backup. |
| `GET` | `/api/scripts/{name}/repair/speakers/preview` | preview speaker repair |
| `POST` | `/api/scripts/{name}/repair/speakers/apply` | apply speaker repair |
| `GET` | `/api/scripts/{name}/repair/content/preview` | preview content repair |
| `POST` | `/api/scripts/{name}/repair/content/apply` | apply content repair |
| `DELETE` | `/api/scripts/{name}` | Delete a saved script. |

#### Project scope (`app/routers/project_scope.py`)

| method | path | what it does |
|---|---|---|
| `POST` | `/api/project/scope/preview` | preview source scope |
| `GET` | `/api/project/scope/entries` | get scope entries |
| `POST` | `/api/project/scope/apply` | apply scope |
| `GET` | `/api/project/scope/undo` | get scope undo |
| `POST` | `/api/project/scope/undo` | undo scope |
| `POST` | `/api/project/scope/discard_undo` | discard scope undo |

#### Voice library and casts (`app/routers/voice_library.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/voice_library` | Return the full library plus the current book's characters with line counts. |
| `POST` | `/api/voice_library/casts` | voice library create cast |
| `POST` | `/api/voice_library/catalog_member` | voice library catalog member |
| `POST` | `/api/voice_library/favorites/{adapter_id}` | Star or unstar one adapter; suggestions prefer compatible favorites. |
| `DELETE` | `/api/voice_library/casts/{cast}` | voice library delete cast |
| `DELETE` | `/api/voice_library/casts/{cast}/members/{key}` | voice library delete member |
| `POST` | `/api/voice_library/save` | Save selected current-book characters into a cast (NARRATOR maps to shared by default). |
| `POST` | `/api/voice_library/match` | Fuzzy-match the current book's characters against a cast (+shared pool). |
| `POST` | `/api/voice_library/match_bulk` | Fuzzy-match the union of characters across several saved books against a |
| `POST` | `/api/voice_library/apply` | Apply confirmed cast members onto the current voice_config by the given mapping. |
| `POST` | `/api/voice_library/apply_bulk` | Apply confirmed cast members onto several saved books' voice_config.json |
| `GET` | `/api/voice_library/earlier_voices` | List the voices of old names that a rebuilt cast list renamed or separated, and who could get each one. |
| `POST` | `/api/voice_library/earlier_voices/apply` | Copy the voice and persona of an old name to one character. The card of the old name stays. |

#### Casting (`app/routers/casting.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/casting/voices` | casting voices |
| `POST` | `/api/casting/marks` | casting mark |
| `POST` | `/api/casting/marks/batch` | casting marks batch |
| `POST` | `/api/casting/lifecycle/batch` | casting lifecycle batch |
| `GET` | `/api/casting/clone_config` | casting clone config |

#### Voice Designer and clone references (`app/routers/voice_design.py`)

| method | path | what it does |
|---|---|---|
| `POST` | `/api/voice_design/preview` | Generate a preview voice from a text description. |
| `POST` | `/api/voice_design/save` | Save a preview voice as a permanent designed voice. |
| `GET` | `/api/voice_design/list` | List all saved designed voices. |
| `DELETE` | `/api/voice_design/{voice_id}` | Delete a saved designed voice. |
| `POST` | `/api/clone_voices/cleanup/prepare` | cleanup prepare |
| `GET` | `/api/clone_voices/cleanup/{token}/audio` | cleanup audio |
| `POST` | `/api/clone_voices/cleanup/accept` | cleanup accept |
| `DELETE` | `/api/clone_voices/cleanup/{token}` | cleanup reject |
| `POST` | `/api/audio_channels/stage` | stage audio channels |
| `GET` | `/api/audio_channels/preview` | preview audio channel |
| `DELETE` | `/api/audio_channels/stage/{token}` | delete audio channel stage |
| `GET` | `/api/clone_voices/list` | List all uploaded clone voices. |
| `POST` | `/api/clone_voices/upload` | Import a reference clip for voice cloning. |
| `DELETE` | `/api/clone_voices/{voice_id}` | Delete an uploaded clone voice. |

#### LoRA training and adapters (`app/routers/lora.py`)

| method | path | what it does |
|---|---|---|
| `POST` | `/api/lora/upload_dataset` | Upload a ZIP containing WAV files and metadata.jsonl. |
| `GET` | `/api/lora/datasets` | List uploaded LoRA training datasets without blocking request handling. |
| `DELETE` | `/api/lora/datasets/{dataset_id}` | Delete an uploaded dataset. |
| `POST` | `/api/lora/train/cancel` | Cancel a running LoRA training subprocess (it holds the global GPU lock for |
| `POST` | `/api/lora/train` | Start LoRA training as a subprocess. |
| `GET` | `/api/lora/models` | List all LoRA adapters without blocking request handling. |
| `GET` | `/api/lora/backups` | Report rollback-backup storage and host free-space pressure. |
| `GET` | `/api/lora/models/{adapter_id}/comparison` | Return validated, paired evaluation audio for a retained candidate. |
| `POST` | `/api/lora/models/{adapter_id}/review/session` | Open a blind A/B human-review session (identities hidden until submit). |
| `GET` | `/api/lora/models/{adapter_id}/review/session/{session_id}/audio/{label}/{probe_id}` | Stream one blind sample (A/B) without revealing which side it is. |
| `POST` | `/api/lora/models/{adapter_id}/review/session/{session_id}` | Record a human listening decision; rejects if evidence changed. Never promotes. |
| `GET` | `/api/lora/models/{adapter_id}/reviews` | Return this adapter's bounded human-review history, newest first. |
| `POST` | `/api/lora/models/{adapter_id}/reviews/cleanup` | Delete this adapter's human-review history, reporting count and space freed. |
| `POST` | `/api/lora/models/{adapter_id}/promote` | Promote the evaluated recommendation while preserving production for rollback. |
| `POST` | `/api/lora/models/{adapter_id}/rollback-promotion` | Restore the production checkpoint preserved by the last promotion. |
| `POST` | `/api/lora/models/{adapter_id}/recover-checkpoint-swap` | Restore production after a process interruption left a swap journal. |
| `DELETE` | `/api/lora/models/{adapter_id}/rollback-backup` | Delete the preserved production checkpoint after explicit confirmation. |
| `DELETE` | `/api/lora/models/{adapter_id}` | Delete a trained LoRA adapter. Built-in adapters cannot be deleted. |
| `POST` | `/api/lora/download/{adapter_id}` | Download a built-in LoRA adapter from HuggingFace. |
| `POST` | `/api/lora/test` | Generate test audio without blocking request handling. |
| `POST` | `/api/lora/preview/{adapter_id}` | Generate or return cached preview audio without blocking request handling. |

#### Dataset Builder (`app/routers/dataset_builder.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/dataset_builder/list` | List existing dataset builder projects. |
| `POST` | `/api/dataset_builder/create` | Create a new dataset builder project. |
| `POST` | `/api/dataset_builder/update_meta` | dataset builder update meta |
| `POST` | `/api/dataset_builder/update_rows` | dataset builder update rows |
| `POST` | `/api/dataset_builder/edit_rows` | dataset builder edit rows |
| `POST` | `/api/dataset_builder/generate_sample` | Generate a sample without blocking the API loop; worker owns its claim. |
| `POST` | `/api/dataset_builder/generate_batch` | Batch generate dataset samples as a background task. |
| `POST` | `/api/dataset_builder/cancel` | Cancel the requested project's worker; unnamed callers target the active job. |
| `GET` | `/api/dataset_builder/status/{name}` | Get per-sample generation status for a dataset builder project. |
| `POST` | `/api/dataset_builder/save` | dataset builder save |
| `DELETE` | `/api/dataset_builder/{name}` | dataset builder delete |

#### Preparer (`app/routers/preparer.py`)

| method | path | what it does |
|---|---|---|
| `POST` | `/api/preparer/start` | Upload audio (and optionally a source EPUB/TXT) and run the preparer |
| `POST` | `/api/preparer/cancel` | preparer cancel |
| `POST` | `/api/preparer/speaker_packages` | Say which packages for speaker detection the Preparer lacks. null means that this is unknown. |
| `GET` | `/api/preparer/list` | List completed dataset ZIP files available for download. |
| `GET` | `/api/preparer/download/{filename:path}` | Download a generated dataset ZIP. |
| `POST` | `/api/preparer/batch/start` | Process previously uploaded audio files sequentially. |
| `POST` | `/api/preparer/batch/upload_start` | Reserve the batch before staging and publishing selected files. |
| `POST` | `/api/preparer/batch/cancel` | preparer batch cancel |

#### Voice Lab (`app/routers/voicelab.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/voicelab/health` | voicelab health |
| `GET` | `/api/voicelab/diagnostics` | voicelab diagnostics |
| `POST` | `/api/voicelab/preflight` | voicelab preflight |
| `GET` | `/api/voicelab/config` | Return the pipeline paths plus whether each resolves on this machine. |
| `POST` | `/api/voicelab/config` | voicelab save config |
| `GET` | `/api/voicelab/inspect` | Preview what a dedup input folder contains so the UI can show readiness. |
| `POST` | `/api/voicelab/start` | Run the selected pipeline stages in sequence as one cancel/pausable job. |
| `POST` | `/api/voicelab/cancel` | voicelab cancel |
| `POST` | `/api/voicelab/pause` | voicelab pause |
| `POST` | `/api/voicelab/resume` | voicelab resume |

#### Benchmark (`app/routers/benchmark.py`)

| method | path | what it does |
|---|---|---|
| `POST` | `/api/benchmark/preflight` | benchmark preflight |
| `POST` | `/api/benchmark/start` | benchmark start |
| `POST` | `/api/benchmark/cancel` | benchmark cancel |
| `GET` | `/api/benchmark/status` | benchmark status |

#### Translated edition (`app/routers/translated_edition.py`)

| method | path | what it does |
|---|---|---|
| `GET` | `/api/translated_edition/pairs` | get translated edition pairs |
| `POST` | `/api/translated_edition/proposals` | create translated edition proposal |
| `GET` | `/api/translated_edition/latest-proposal` | get translated edition latest proposal |
| `GET` | `/api/translated_edition/proposals/{proposal_id}` | get translated edition proposal |
| `POST` | `/api/translated_edition/proposals/{cancel_token}/cancel` | Request a stop after the current row for one in-flight preview. |

<!-- api-reference-end -->
