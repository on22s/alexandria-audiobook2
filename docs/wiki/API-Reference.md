# API reference

**Voice-save migration:** Previously unbound `/api/save_voice_config` clients must migrate.
Before editing, capture `GET /api/voice_config/snapshot`, then send
`{"revision": snapshot.revision, "book_token": snapshot.book_token, "voices": changes}`
to `POST /api/voice_config/save`, as the current UI does. The legacy raw-map
examples below require both originating snapshot values as explicit `revision`
and `book_token` query parameters. Missing guards or stale identity return 409;
reload and review the current book before retrying. Never obtain fresh guards
merely to submit a payload created for an earlier book.

Everything the web interface does is an HTTP call, so the app can be scripted. This page shows
the common tasks with examples. The **generated API inventory**, built from
`app/api_contract/routes.json` and the route docstrings, is in the README's
[API reference](../../README.md#api-reference); the interactive docs are at `/docs` and the
OpenAPI schema at `/openapi.json` on a running app.

## Basics

- **Address:** `http://127.0.0.1:<port>`. Pinokio chooses the port; Docker uses 4200. The
  examples below use `http://127.0.0.1:4200`.
- **Authentication:** off by default. If you set `ALEXANDRIA_AUTH_PASSWORD`, every request
  needs HTTP Basic credentials — see the README's
  [Authentication](../../README.md#authentication-optional) section.
- **Background tasks:** long jobs start in the background. Poll
  `GET /api/status/<task>` until `running` is false, or `GET /api/status/eta` for the progress and
  time left of whatever is running.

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

`generate_script` always works on the active book — the last one uploaded, or one chosen with
`POST /api/uploads/select`. It does not take a file name.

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
| `character_style` | custom, builtin_lora, lora | the identity anchor sent with every line |
| `style_timeline` | custom, builtin_lora, lora | change points: `{"from_index": N, "character_style": "..."}` |
| `seed` | all | random seed; `"-1"` for random |
| `ref_audio`, `ref_text` | clone | the reference audio and its exact transcript |
| `adapter_id`, `adapter_path` | builtin_lora, lora | adapter ID and path (`builtin_lora/<id>` for built-in, `lora_models/<id>` for trained) |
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
