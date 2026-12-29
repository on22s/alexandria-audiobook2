# Project structure

[Find saved files](#output-files) · [Locate a module](#repository-map) · [Check model and data credits](#models-and-data)

## How a book becomes audio

![Alexandria architecture, with the book workflow across the top and the modules for each stage below](../architecture.png)

1. The app imports the source, repairs text and checks the input.
2. The script pipeline splits dialogue from narration, identifies speakers
   and adds delivery instructions. It checks the output and saves progress
   for recovery.
3. You review the script and character names, then choose a cast.
4. The speech engine renders and checks batches of lines.
5. You listen in the Editor, correct lines, merge the audio and export it.

Edit the [diagram source](../architecture.drawio.svg) to update the picture.

## How Pinokio selects GPU support

[Pinokio's installer](../../install.js) uses [the environment settings](../../python_environment.js)
and [the PyTorch installer](../../torch.js) to choose packages for your system.
It also builds [llama-cpp-python](../../llama_cpp.js) and
[whisper.cpp](../../tools/build_whisper.py) for the Preparer.

- On Windows and Linux with NVIDIA cards, both builds use CUDA.
- On Linux with AMD graphics, both use HIP. The installer reads the
  card's `gfx` target from `rocminfo`. The project has tested the
  RX 9070 XT (RDNA4) with ROCm 7.2.
- On Apple Silicon, the builds use Metal. The [speech engine](WEB_INTERFACE.md)
  has its own device settings.

## Output files

By default the data folder is the repository root, with two exceptions.
The app stores settings in `app/config.json` and uploads in `app/uploads/`.
To use a different data folder, set `ALEXANDRIA_DATA_DIR` before you start
the server. The app then uses `config.json` and `uploads/` directly inside
that folder. See [the runtime paths](../../app/core.py) and
[get_app_storage_path](../../app/utils.py).

| Path relative to the data folder | Contents |
|---|---|
| `config.json`, `uploads/` | Settings and reusable source books, subject to the defaults above |
| `annotated_script.json`, `voice_config.json`, `character_aliases.json` | The active script, voices and aliases |
| `scripts/<name>.json`, `scripts/<name>.voice_config.json` | A saved script and its voice settings |
| `voice_library.json` | Reusable casts |
| `chunks.json`, `voicelines/` | Render state and individual WAV or MP3 files |
| `cloned_audiobook.mp3`, `audiobook.m4b` | The merged 128 kbps MP3 and chaptered M4B |
| `chapter_exports/` | Chapter files and ZIP archive |
| `manual_llm/pending.json`, `manual_llm/response.json` | A manual request and its reply |
| `lora_models/`, `lora_datasets/`, `designed_voices/`, `clone_voices/` | Adapters, training data and voice references |
| `logs/api/`, `logs/review_responses.log` | Task logs and model replies. Check for private text before sharing. |
| `reports/`, `run_history/` | Reports and run records. Use `GET /api/runs` for history. |

Built-in adapters stay in `builtin_lora/` at the repository root.
The [results index](../../RESULTS_INDEX.md) points to measurements in
`ab_test_runtime/experiments/` and other folders in the repository.
Changing the data folder leaves those paths alone.

### Docker storage

[Compose](../../docker-compose.yml) mounts `./data/runtime` at
`/alexandria/runtime`. Separate mounts keep earlier uploads, scripts,
voice assets, datasets and per-line audio in their existing folders
under `./data/`. For example, `./data/output` holds `voicelines/`.

At startup, the container uses root to give the `alexandria` account
ownership of the mounted data and model cache. The first start after
an upgrade can take longer with large folders. The app runs as
`alexandria` with user and group IDs of 1000. On Linux, a different
host user ID may need elevated permissions to edit those files.

## Repository map

The [module map](../../codebase-analysis-docs/CODEBASE_KNOWLEDGE.md#split-modules)
pairs entry points with implementation files. An asterisk groups files
with the same prefix.

```
alexandria-audiobook2/
├── app/
│   ├── app.py                       # FastAPI app: routers, auth, static mount
│   ├── routers/                     # FastAPI
│   │   ├── script.py, ruijerd_script_*.py
│   │   ├── editor.py, ariel_*.py
│   │   └── system.py, voices.py, lora.py, …
│   ├── ruijerd_*.py, ariel_*.py, julie_*.py, rudeus_*.py, pursena_*.py
│   ├── core.py, perugius_*.py       # process_state, GPU lock, ETA
│   ├── three_pass_generate.py, sylphiette_*.py
│   ├── pass_quality.py, roxy_*.py, dialogue_spans.py, aisha_*.py
│   ├── script_preflight.py, zenith_*.py, cast_list.py, paul_*.py
│   ├── book_state_transaction.py, ghislaine_*.py
│   ├── attribution_prompt_variants.py, default_prompts*.txt
│   ├── generate_script.py, badigadi_*.py, review_script.py, cliff_*.py
│   ├── review_startup.py, atofe_*.py, generate_personas.py, elinalise_*.py
│   ├── find_nicknames.py, speaker_identity.py, luke_*.py
│   ├── llm_provider.py              # profiles, retries, reasoning shape, manual transport
│   ├── lmstudio_settings.py, llm_bench.py
│   ├── tts.py                       # TTSEngine: PyTorch, MLX, Gradio
│   ├── project.py, orsted_*.py, project_scope_exports.py, geese_*.py
│   ├── readalong_export.py, talhand_*.py, epub_readaloud.py, norn_*.py
│   ├── qwen_align.py, linia_*.py
│   ├── train_lora.py, voice_reference.py
│   ├── verify_release.py            # release verifier
│   ├── experiments/                 # measurement scripts (lora_serving_eval, voice_drift,
│   │                                #   aligned_japanese_accent, quote_segmenter, …)
│   ├── tests/                       # unit tests; inventory in unit_test_inventory.json
│   ├── static/index.html            # the single-page app (no build step)
│   ├── static/js/app-core.js, static/js/app-eris-*.js
│   ├── static/js/app-kishirika-*.js, static/js/app-workbench.js
│   └── requirements.txt, constraints-fastapi.txt
├── review_prompts.txt               # prompt template for the review pass
├── ab_test_runtime/experiments/     # experiment results in the index
├── builtin_lora/                    # shipped voice adapters
├── docs/                            # architecture diagram, screenshots, audits, results, history
├── alexandria_preparer_rocm_compatible.py, zanoba_*.py
├── alexandria_alignment.py, nanahoshi_*.py
├── alexandria_batch_processor.py, alexandria_compare.py
├── tools/voice_lab/                 # Voice Lab stage scripts and dataset audit
├── gpu_job.sh, gpu_pause.sh         # the local experiment queue (one job per card)
├── ready.sh, resolve_generated.sh
├── GOALS.md, RECIPES.md, RESULTS_INDEX.md, HF_MODEL_GUIDE.md
├── install.js, start.js, update.js, reset.js, pinokio.js, pinokio.json
└── Dockerfile, docker-compose.yml, alexandria_colab.ipynb
```

## Contributing

Send pull requests to `main` in `on22s/alexandria-audiobook2`.
Follow the [contribution guide](../../.github/CONTRIBUTING.md) and its
[directions for AI agents](../../.github/CONTRIBUTING.md#directions-for-ai-agents).

- Run `./ready.sh` before committing. It installs the Git hooks, refreshes
  derived files and runs the release verifier. Regenerate indexes and
  audits after a merge. The `merge=ours` entries in `.gitattributes` rely
  on those hooks. Keep the [test inventory](../../app/tests/unit_test_inventory.json)
  in sync with discovery. The [test workflow](../../.github/workflows/tests.yml)
  checks that all eight shards together run the full inventory.
- To update the [route tables](../wiki/API-Reference.md#routes), run
  `python app/update_readme_api_reference.py` after updating the API contract.
- Dropdown tests need Chrome, Edge or Chromium. If detection fails,
  set `AA2_TEST_BROWSER` to the executable. A missing browser fails the test.
- Read rules 19 through 26 in [CLAUDE.md](../../CLAUDE.md) before editing
  [goals](../../GOALS.md) or [recipes](../../RECIPES.md). Cite the artifact
  for each measurement and explain your interpretation separately.
  Use this fork's settings when they differ from upstream.

## Models and data

Check [third-party notices](../../THIRD_PARTY_NOTICES.md) for licenses
and [the release guide](../../HF_MODEL_GUIDE.md) for adapter training data.

- [Qwen3-TTS](https://github.com/Qwen/Qwen3-TTS) and
  [Qwen3](https://huggingface.co/Qwen) from Alibaba's Qwen team and
  [Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B)
  use Apache-2.0.
- [llama.cpp](https://github.com/ggml-org/llama.cpp),
  [whisper.cpp](https://github.com/ggml-org/whisper.cpp) and
  [selectolax](https://github.com/rushter/selectolax) use MIT.
  The bundled [Lexbor](https://github.com/lexbor/lexbor) uses Apache-2.0.
- Speaker tests use the Project Dialogism Novel Corpus (PDNC) by
  Vishnubhotla, Hammond and Hirst, RiQuA by Papay and Padó, and DraCor.
  The project requested permission for PDNC annotations because they
  lack an explicit license. Public-domain novels and their annotations
  have separate rights. The public attribution adapters use only
  training text from PDNC, RiQuA and DraCor.
- Voice comparisons use human readings from Kokoro, LJSpeech,
  Hi-Fi TTS and AISHELL-3.

The [original contributions](../../README.md#acknowledgements) include the
MIT [instruction lexicon](../../app/experiments/instruct_lexicon.py), merge fixes in #534,
integrated graphics support in #573, and provider settings in #574.
The external speech server pool follows the proposal in #532.
