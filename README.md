<p align="center">
  <img src="icon.png" alt="Alexandria 2 logo" width="200">
</p>

# Alexandria Audiobook2

[![Tests](https://github.com/on22s/alexandria-audiobook2/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/on22s/alexandria-audiobook2/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/github/license/on22s/alexandria-audiobook2?style=flat-square)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue?style=flat-square&logo=python&logoColor=white)](#requirements)
[![Hugging Face Adapters](https://img.shields.io/badge/Hugging%20Face-Adapters-yellow?style=flat-square&logo=huggingface)](https://huggingface.co/Om22s/alexandria-qwen3-attribution)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/on22s/alexandria-audiobook2/blob/main/alexandria_colab.ipynb)

English | [中文](README_CN.md) | [日本語](README_JA.md) | [Español](README_ES.md) · [**Listen to a sample (MP3)**](https://github.com/user-attachments/files/25276110/sample.mp3)

Alexandria Audiobook2 turns a book into an audiobook with a different voice for
every character. You give it a `.txt`, `.md`, `.epub`, or supported `.docx` file.
A language model works out who says each line and how it should sound, a
text-to-speech model reads it, and you get an MP3 or a chaptered M4B.

- Three-pass LLM script annotation and review with checkpoints, pause, and resume.
- Local Qwen3-TTS for CustomVoice, Clone, Voice Design, and LoRA voices, plus external Gradio pools for CustomVoice and Clone.
- Voice Lab tools for alignment, dataset building, LoRA training, profiling, naming, and blind evaluation.
- Exports to combined MP3, chapter files, chaptered M4B, Audacity packages, and EPUB read-along.
- README editions and UI locales in English, Chinese, Japanese, and Spanish, with 10 TTS languages.

https://github.com/user-attachments/assets/6869e3bf-a9fb-49a4-a1ff-18cfd069c492

| Script generation | Character voices and series cast |
| :---: | :---: |
| <img width="100%" src="docs/screenshots/script.png" alt="Script tab showing the source text preview, alias merging, and review options"> | <img width="100%" src="docs/screenshots/voices.png" alt="Voices tab showing a voice and a character style for each speaker"> |

## Where to start

| I want to… | Start here |
|---|---|
| **Make an audiobook** | [Install](#installation), then follow [your first audiobook](#your-first-audiobook). |
| **Pick a model for my graphics card** | [Which model for your card](#which-model-for-your-card), then the [full guide](docs/wiki/Which-Model-For-Your-Card.md). |
| **Understand the research results** | [Results at a glance](#results-at-a-glance), then [RECIPES.md](RECIPES.md) and the [Muse quant comparison](docs/results/muse-quant-baselines.md). |
| **Find a particular run or its raw data** | Search the [results index](RESULTS_INDEX.md); each entry links to the committed artifact. |
| **Browse all documentation** | The [documentation map](docs/README.md) lists user guides, operations notes, results and history. |
| **Contribute** | The [project wiki](https://github.com/on22s/alexandria-audiobook2/wiki), then [Contributing](#contributing) and [GOALS.md](GOALS.md). |

You do not need to read any of the research sections to install or use the app.

## Research and development

It is a research fork of [Alexandria](https://github.com/Finrandojin/alexandria-audiobook).
What makes it different is that **every choice is measured**:

- which model and prompt pick the right speaker, scored against books where
  people have labelled every line;
- how close a generated voice gets to a real human reading;
- whether details like Japanese pitch accent survive synthesis.

The settings that won are the defaults, and every alternative stays selectable
in the Setup tab. For example, the `michel2_full` attribution prompt became the
default on 2026-09-19, once the last model family confirmed it was best. The
numbers, the failures and the recipes are all in this repository.

**Key documents**

- **[GOALS.md](GOALS.md)**: what "good" means for each goal, with the current measurement
- **[RECIPES.md](RECIPES.md)**: the training and serving settings that worked, each with the look-alike setting that failed
- **[RESULTS_INDEX.md](RESULTS_INDEX.md)**: every experiment artifact
- **[Adapters on Hugging Face](https://huggingface.co/Om22s/alexandria-qwen3-attribution)**, and **[HF_MODEL_GUIDE.md](HF_MODEL_GUIDE.md)** for how they are released

---

## Requirements

- **[Pinokio](https://pinokio.computer/)**, or Docker / Google Colab (see [Installation](#installation)).
- **A language-model (LLM) server** the app can reach through an OpenAI-compatible API.
  The app does not include one. Any of these works:
  - [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server`: every number in
    this README was measured with it. It supports `--lora` for the attribution adapters
    and `--reasoning-budget` for reasoning models.
  - [LM Studio](https://lmstudio.ai/) or [Ollama](https://ollama.ai/).
  - A hosted API. DeepSeek v4-pro was measured; any OpenAI-style endpoint works.

  [Recommended LLM models](#recommended-llm-models) lists what each model size gets you.
- **A GPU for speech generation**: 8 GB of VRAM minimum, 16 GB recommended.
  - Each Qwen3-TTS model takes about 4.2–4.3 GB of VRAM in `bfloat16` right after loading (measured on an NVIDIA L4: 4.18 GB PyTorch allocated, 4.31 GB PyTorch reserved, 4,277 MiB increase in `nvidia-smi`; `#1133` measured 4.17–4.20 GB of weights). The rest of the memory decides the batch size.
  - The LLM needs its own memory. A 16 GB card can hold a 9–13 GB language model
    *or* render audio. The app's GPU lock stops the two from colliding, unless you
    tell it the LLM runs somewhere else.
- **RAM**: 16 GB recommended.
- **Disk**: about 20 GB for the environment and TTS weights, plus your LLM files and audio.

### GPU compatibility

| GPU | OS | Speech (TTS) | Notes |
|-----|----|--------------|-------|
| **NVIDIA** | Windows / Linux | full | CUDA build via `torch.js`; whisper.cpp built with CUDA for the Preparer |
| **AMD discrete** | Linux | full | ROCm; tested daily on an RX 9070 XT (RDNA4, ROCm 7.2). llama-cpp-python and whisper.cpp are built with HIP for your `gfx` target during install |
| **AMD APU / integrated** | Linux | full, slower | TTS runs in fp32 (bf16 is broken on the 660M/680M/780M class); everything else is the same |
| **AMD** | Windows | CPU only | ROCm is not available on Windows; use Linux for GPU |
| **Apple Silicon** | macOS | CPU or experimental MLX | The `auto` local TTS device uses CPU. MPS can be selected in `config.json`, but on an M4 it was slower and less accurate (#1650). **Apple MLX (experimental, Apple Silicon)** is also available under **TTS Mode** (supports custom, cloned, designed, and LoRA voices; ensembles need Local). whisper.cpp is built with Metal |
| **Intel** | macOS | CPU only | |

We build and test the app on Linux with an AMD graphics card, and we also fix problems on Windows
with an NVIDIA card. For any other system, we need help from someone who has it, because we can't
afford a computer for each one. If the app doesn't work for you, [open an issue](https://github.com/on22s/alexandria-audiobook2/issues/new/choose)
with your system, your graphics card, your steps and the full error message. First remove any private
text, book text and file paths from it. The [status page](https://github.com/on22s/alexandria-audiobook2/issues/3775)
explains how you can help us debug.

> **More documentation:** the project docs explain [voice types](docs/wiki/Voice-Types.md),
> [LoRA training](docs/wiki/Training-Guide.md) and
> [batch generation](docs/wiki/Batch-Generation.md).
> Where this fork behaves differently from the upstream project, this README and `RECIPES.md` are correct.

## Installation

### Option A: Pinokio (recommended)

1. Install [Pinokio](https://pinokio.computer/).
2. In Pinokio, click **Download** and paste `https://github.com/on22s/alexandria-audiobook2`.
3. Click **Install**. This:
   - creates `app/env`;
   - installs the right version of torch for your machine (`torch.js`) and pins it,
     so no later step can swap it for a CPU-only build;
   - builds llama-cpp-python and whisper.cpp for your GPU.
4. Click **Start**, then **Open Web UI**.

Pinokio installations use Python 3.14, or 3.12 on a Mac with an Intel chip. Python 3.10 and 3.11 are no longer tested or supported. The app still starts with them and shows a notice. The version that you have now keeps starting. Only a version released after February 28, 2027 may need Python 3.12 or newer. If your installation has an older Python, the next **Update** moves it:

- The installer builds a new environment beside the old one, checks it, and then swaps the two. The check starts the app and calculates on your GPU. If the update stops or the check fails, the app keeps the old environment. Start the app as usual, or run **Update** again.
- Linux with an AMD card has a second environment, `preparer_env`, for the Preparer. The update moves it in the same way, after the app. If this part fails, the app works, and the Preparer keeps its old environment. The old one stays in `.preparer_env-previous` until the next update. Before you install an older version of the app, go back to this one too: delete `preparer_env`, and rename `.preparer_env-previous` to `preparer_env`.
- The move downloads up to 5 GB, or up to 8 GB on Linux with an AMD card. It needs 20% more free disk space than `app/env` and `preparer_env` use together. Without that space, the update keeps your current Python and says how much space it needs.
- Your books, voices, and settings are not part of the environment, so the move does not touch them.
- The old environment stays in `app/.env-previous` until the next update. To go back to it, stop the app, delete `app/env`, and rename `app/.env-previous` to `app/env`. Go back to it before you install an older version of the app, because older versions cannot install on Python 3.14. The next **Update** moves the app to the newer Python again. To stay on the old Python for 30 days, create an empty file named `app/.env-wait` first.
- If the new environment cannot use your GPU or `llama_cpp` and the old one can, the app keeps the old one. Updates then wait 30 days before they try again. If the old one has Python 3.10 or 3.11, the same update first tries once more, with Python 3.12 and an older PyTorch. This can download PyTorch again.
- Packages that you installed in `app/env` yourself are not in the new environment. Install them again after the move.
- The new Python is in the `.python` folder of the app. Do not delete that folder.

If the check fails in a new installation, the installer tries once more, with Python 3.12 and an older PyTorch. On a Mac with an Intel chip, the second try uses the same versions as the first.

### Option B: Google Colab (no install)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/on22s/alexandria-audiobook2/blob/main/alexandria_colab.ipynb)

Runs the app on a free T4 GPU. You need a free [ngrok](https://dashboard.ngrok.com/signup)
account for the tunnel; the notebook walks you through it.

See the [Colab guide](docs/guides/COLAB.md) for installation errors and logs,
temporary storage, and the Ollama-to-TTS GPU handoff.

### Option C: Docker (NVIDIA)

```bash
git clone https://github.com/on22s/alexandria-audiobook2.git
cd alexandria-audiobook2
docker compose up --build
```

- Needs [Docker](https://docs.docker.com/get-docker/) with the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).
- For a GTX 900 or GTX 10 card, write `ALEXANDRIA_PYTORCH=2.14.1-cuda12.6` in a file named `.env` beside `docker-compose.yml` before you build. Do not do this for an RTX 50: that image does not run it.
- The interface is at `http://localhost:4200`.
- TTS weights download into a volume the first time you render.
- Uploads, voice settings, adapters and audio are kept on disk through a bind mount.
- At startup, the container uses root to give `alexandria` ownership of the mounted folders under `./data/` and the model cache.
  The app then runs as `alexandria` with UID and GID 1000. The first start after an upgrade may take longer for large folders.
  On Linux, if your host UID differs from 1000, you may need `sudo` to edit those files.

> **Security:** Compose publishes the port on `127.0.0.1` only. The container itself
> binds `0.0.0.0`, because Docker needs that for forwarding. If you publish the host port
> on `0.0.0.0`, also set `ALEXANDRIA_AUTH_PASSWORD` — see
> [Authentication](#authentication-optional).

### Windows without Pinokio: move to Python 3.14

This section is for an installation that you made yourself with `python -m venv`. Nothing moves it for you. Python 3.10 and 3.11 still start the app after `git pull`, but they are no longer tested or supported. A version released after February 28, 2027 may need Python 3.12 or newer. On Linux or a Mac, make the new environment in the same way. The table in `python_environment.js` has the PyTorch versions for each kind of computer.

1. Install Python 3.14 from [python.org](https://www.python.org/downloads/windows/). Do not use 3.14.1, because torchvision does not support it.
2. Stop the app.
3. Open a Command Prompt in the `app` folder and make the new environment. The old one stays in `.env-previous`.

   ```bat
   ren env .env-previous
   py -3.14 -m venv env
   env\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
   env\Scripts\python -m pip install -r requirements.txt
   env\Scripts\python -m pip install --no-deps qwen-tts==0.1.1
   env\Scripts\python ..\tools\prepare_librosa_cache.py
   ```

   `cu126` is for NVIDIA cards from the GTX 900 to the RTX 40. For an RTX 50, use `cu130`.
4. Check that PyTorch can calculate on your card. This command must print the name of the card and `8.0`:

   ```bat
   env\Scripts\python -c "import torch; print(torch.cuda.get_device_name(0), torch.ones(8, device='cuda').sum().item())"
   ```

5. Start the app with `env\Scripts\python app.py`. If it works, you can delete `.env-previous`.

To go back at any time, stop the app and run these commands in the `app` folder:

```bat
rmdir /s /q env
ren .env-previous env
```

To update the packages after a later `git pull`, stop the app and run these commands in the `app` folder. They work with every Python that starts the app:

```bat
env\Scripts\python -m pip uninstall -y gradio orjson
env\Scripts\python -m pip install -r requirements.txt
env\Scripts\python -m pip install --no-deps qwen-tts==0.1.1
```

Always install `qwen-tts` with `--no-deps`. Without it, `pip` also installs `gradio`, which the app does not use, and an older Pillow with known security problems. `pip` can report that `qwen-tts` requires `gradio`, which is not installed. You can ignore that message.

## First launch: what to expect

### 1. Start an LLM server first

Alexandria does not include a language model. Before you generate a script, one of these
must be running and reachable from the **Base URL** in the Setup tab.

- **llama.cpp** (recommended; the numbers here were measured with it):

  ```bash
  llama-server -m Qwen3-14B-Q4_K_M.gguf --host 127.0.0.1 --port 8090 \
    -ngl 99 -c 8192 --parallel 1 --flash-attn on \
    --reasoning on --reasoning-format deepseek --reasoning-budget 1024
  ```

  In Setup, use Base URL `http://127.0.0.1:8090/v1`, API key `local`, and as the model
  name whatever `--alias` says (or the file name).

- **LM Studio**: load a model, start its server, and use `http://localhost:1234/v1`.
  **Optimize LM Studio settings** applies the app's guarded, model-specific load settings;
  its local fallback is 8,192 tokens and one slot, not a universal 32k setting.

- **Ollama**: use `http://localhost:11434/v1` and the model name that `ollama list` shows.

- **A hosted API**: set **LLM Location** to *Remote*, paste the URL and key (or
  `env:DEEPSEEK_API_KEY` to read the key from an environment variable), and open
  **Provider request options**. Set **Runs on this machine's GPU?** to **No** so audio can render while the hosted model works.

The command is a starting configuration for a small first run, not a guarantee that every
request fits. Use your downloaded model's actual path. Context must hold the full prompt
(including roster and surrounding text) plus the response and any reasoning tokens. Larger
batches, review windows or custom prompts may need more; see
[choosing a context size](docs/wiki/Setup-and-Serving.md#choosing-a-context-size).
Attribution adapters are optional and must match their training prompt; leave them out of
the first run, then follow [Adapters](#adapters).

**Reasoning ("thinking") models work well, better in fact.** Set **Reasoning effort**
to *low* and let the server cap the budget. Do not add `<think>` to the banned tokens.
Click **Test Connection** in Setup to confirm the connection and see what the model answers.

### 2. The first speech generation downloads about 4.5 GB

The Qwen3-TTS weights (about 4.5 GB on disk, or about 4.2–4.3 GB of VRAM loaded in
`bfloat16` per variant: CustomVoice, Base for clone and LoRA voices, and VoiceDesign)
download the first time you render. Watch the Editor's log. A download stuck at 0% is a
network problem, not a frozen app.

### 3. The first batch is slower

The model has to load, and if **Compile Codec** is on, `torch.compile` takes another
30–60 seconds. The Editor's activity line tells you which one is happening.

### 4. GPU memory decides what can run at the same time

Speech needs about 4.2–4.3 GB of VRAM after loading (`bfloat16`) plus room for batches,
and an LLM on the same card needs its
own space. The GPU lock therefore refuses to start audio while script generation is using
the card, *unless* the active LLM profile is marked as not on this GPU (a hosted API or
a second machine). Then annotation and rendering can run together.

### 5. Where to look when something goes wrong

- The **activity line** under the Script tab's Generate button: what the run is waiting
  on, which attempt it is on, and how much time is left.
- `logs/api/<task>-latest.log`: the full log of every background task.
- `logs/llm_responses.log` and `logs/review_responses.log`: every LLM reply during script
  generation and review, with the finish reason, token counts and time taken. The
  `*.requests.log` beside each holds the exact request behind every reply (matched by its
  `request=` id), so a bad reply can be replayed.
- `GET /api/status/eta` and `GET /api/status/<task>` for anything that is running.
- The **Reports** tab: run history with artifacts, and review checkpoints.

For a bug report, open **Setup**, then **Speech engine**, then **TTS timing, loaded models and
support report**, then **Download failure log**. The same download is available
at GET /api/logs/diagnostics?download=true. It includes the latest bounded
failure records and one rotated predecessor (logs/api/diagnostics-latest.log
and .previous), not every historical failure. Records include task/stage,
exception type, traceback frame locations, status/exit codes where available,
and hashed resource identifiers. They omit exception messages, source lines,
request bodies, credentials, book text and full user paths. A blank log means
no evidence was retained, not that the app is error-free; a full/read-only disk
can prevent persistence (check the server console warning).

Attach the existing **support report** for runtime/OS/GPU information where
available, and state your AA2 version or commit, what you clicked, and when.
Review every attachment before sharing: older task and LLM response/request
logs can contain private source text or provider details. Downloads stay local;
the app does not automatically submit a bug report or upload these files.

## Your first audiobook

Follow **Setup, Script, Voices, Editor, and Result** in order. The screenshots show the existing
interface; labels may vary by build. First success means downloading an MP3 and listening
for missing lines and incorrect speakers.

### Before you start

- Start with a few paragraphs as `.txt`, `.md` or `.epub`, rather than a whole book.
  Save [this original two-character sample](docs/examples/first-book.txt) as a `.txt` file
  to try the complete flow without finding a book first.
- An LLM server running (see [the previous section](#1-start-an-llm-server-first)).
  A 9 GB Qwen3-14B model on a 16 GB card is enough for a good script;
  [Recommended LLM models](#recommended-llm-models) says what each size gets you.
- Time for the first model download and warm-up. Runtime depends on text length, model,
  hardware and settings; the Script tab estimates remaining time after it has made progress.

### Step 1: Setup

The Setup sidebar has a **Interface language** selector above the setting
finder. The whole interface is translated into Simplified Chinese (`zh-CN`),
Japanese (`ja`) and Latin American Spanish (`es-419`); English remains the
default and the authored source. All three catalogs are machine drafts, so the
picker marks them **(draft)** until a native reviewer approves that locale, and
a translated safety message keeps the authored English beneath it. **Task logs
and subprocess output stay English in every locale**: they are a debugging
transcript that must stay greppable (`logs/api/*.log`). The optional
**Pseudo-English** mode expands every message for layout testing and is not a
translation. The preference is browser-local, synchronizes between same-origin
tabs when storage is available, and never changes book, TTS or transcription
language, configuration values or submitted technical identifiers. Unsupported
locales, including RTL language codes, fall back to English without changing
layout direction.

For troubleshooting, **Setup > Speech engine > Refresh report** shows the exact
local support-report JSON before download. Nothing uploads automatically. See
[support report contents and privacy limits](docs/support-report.md) before sharing.

![Setup screen: LLM connection and TTS settings](docs/screenshots/setup.png)

1. Pick **LLM Location** (Local or Remote).
2. Fill in **Base URL**, **API Key** and **Model Name**. The refresh button lists the
   models the server offers.
3. For a reasoning model, set **Reasoning effort** to *low*.
4. Click **Test Connection**.
5. Open **Speech engine** and leave **TTS Mode** on **Local Model (built in)** and **Device** on **Auto (best available)**. **Auto-Configure** fills in the TTS batch
   settings for your card.
6. The attribution prompt is already `michel2_full`, the project's
   measured default; model-specific exceptions are in the results below. To inspect or change it, turn on **Expert settings** in the Setup sidebar and open **Prompt studio**.
7. Click **Preview changes** if you want to review what will change, then click **Save Configuration**.

### Step 2: Script

![Script screen: upload text and generate an annotated script](docs/screenshots/script.png)

1. Choose the book, or reuse one you uploaded before.
2. If the novel is told in the first person, type that character's exact name.
3. Click **Test this book with the LLM** to sample the book first. A pass does not guarantee
   every later chunk will work. Then click **Generate Annotated Script**. The activity line shows the three steps as they
   run: *Step 1 (split) · unit 3 of 41, asking the model*, then *Step 2 (speakers)*,
   then *Step 3 (delivery)*, with retries and, once it knows its speed, the time left.
   - You can **Pause**, **Save snapshot** (keep the finished part as a script),
     **Start over**, or later **Resume failed run**.
4. When it finishes, you can optionally:
   - run **Review Script** or **Contextual Review (+/- N entries)**;
   - run **Find Nicknames** and **Edit aliases**, so "Betty" and "BEATRICE" share a voice;
   - click **Save Current** to keep the script in your library.

### Step 3: Voices

![Voices screen: assign a voice to each speaker](docs/screenshots/voices.png)

Every speaker gets a card, including the narrator. For the first run, assign a
**CustomVoice** preset to each card and preview it. This avoids needing a reference recording
or a trained adapter. Once that works, try the other options below.

For each character, either:

- choose a voice type yourself: **Custom voice** (fastest), **Built-in LoRA voice**, **Clone voice**, **LoRA voice**, **Voice Design**, or **Character ensemble**; or
- click **Generate Personas**: the model describes each character, renders a reference
  voice, and assigns it as a clone voice.
  - By default this runs only for characters *without a voice yet*.
  - "Save the current voices to the library first" keeps what you already have.

Other tools on this tab:

- **Suggest LoRA Voices** matches trained voices to characters.
- A card's **style timeline** lets a voice change from a given line onward ("older after
  the time skip"), while the identity anchor keeps it recognisably the same person.
- **Save to cast** and **Apply cast** carry a cast of voices across a series.

### Step 4: Editor

![Editor screen: listen, correct and render chunks](docs/screenshots/editor.png)

1. **Render Pending** renders every chunk in batches.
2. Listen, edit the text or the delivery instruction inline, and regenerate any single
   chunk.
3. In **Take review queue**, click **Check Voices** to run the drift check, then check **Show only drift in table** to see chunks
   whose audio drifted away from their speaker's voice.
4. Open **Batch & Tools** and click **Merge to MP3**.

### Step 5: Result

- Play the audiobook and download the MP3, or click **Download All (zip)** for MP3 and M4B together.
- **Chapter-by-Chapter Export** (**Export chapters**) with a filename template.
- **Export to Audacity** for one track per speaker.
- **Export M4B** with title, author, narrator, cover, and chapter markers.

### If something goes wrong

The activity line names what the run is waiting on. Check `logs/api/<task>-latest.log`,
then see [Troubleshooting](#troubleshooting).

## Web interface

<details>
<summary>Expand the screen-by-screen guide to Setup, Script, Voices, Editor and the tools</summary>

The interface has a **Workspace** overview, a **five-step pipeline** (the numbered tabs), and **Advanced** tools: Designer,
Casting, Preparer, Dataset, Training, Voice Lab, and Reports. The header shows the commit of the
running build, GPU memory in use, and a theme button that cycles through eight themes (Light, Night, Super Night, Cyberpunk, Bread, Leek, PC-98 Light, and PC-98 Dark). Every setting on the numbered tabs
has help on its control or label: hover or focus it for half a second to see what the setting
does and, where there is a measurement, what we recommend and why. Escape dismisses help.

### 1 · Setup

The Setup sidebar shows **Connection** and **Speech engine** by default. Turn on **Expert settings** in the sidebar to reveal **Limits & retries**, **Audio & timing**, **Generation**, **Script strategy**, and **Prompt studio**. Use **Find a setting** to search labels and help text, and click **Preview changes** next to **Save Configuration** to inspect pending edits before saving. At the bottom of Setup, **Enable task notifications** turns on optional browser desktop notifications when background tasks finish.

**Connection** (two profiles, *Local* and *Remote*, each remembered separately; timeouts, retries, backoff, and token budgets are in **Limits & retries** after enabling **Expert settings**):

- **Base URL**, **API Key** (or `env:NAME`), **Model Name** (refresh lists the server's
  models). **Test Connection** shows the model's reply.
- **Request timeout**, **Connect timeout**, and **Minimum interval** between requests.
- **API retries** and **When retries run out** (fail the chunk, or pause the run), plus
  **Initial backoff**, **Backoff multiplier**, **Maximum backoff** and **Backoff jitter**.
- **Custom headers** and **Custom request body** (JSON) for providers that need them.
- **How requests are sent**: `http`, or `manual`. In manual mode the app writes each
  request to `manual_llm/pending.json`, and the Script tab shows a panel where you copy
  the prompt and paste the reply. You act as the model.
- **Runs on this machine's GPU?** Select **No** under **Provider request options**; then script generation and audio rendering may
  run at the same time.
- **Reasoning effort**: none / low / medium / high, sent to every LLM call in the format
  each provider expects.
- **Fail over to the other profile when this one gives up**.
- **Remote SSH host alias**: for a remote LM Studio that the app can inspect and
  optimise over SSH.

**Speech engine** (pauses and synthesis recovery settings are in **Audio & timing** after enabling **Expert settings**):

- **TTS Mode** (**Local Model (built in)** / **External Server** / **Apple MLX (experimental, Apple Silicon)**), **TTS Server URL**, and **Server pool** (one URL
  per line, one locked client per configured worker), **External call timeout**.
- **Device** (**Auto (best available)** / **CUDA GPU 0** / **CUDA GPU 1** / **CPU**; `mps` can be set in `config.json`), **TTS Language**.
- **Parallel Workers**, **Batch Seed**.

**Audio & timing** (enable **Expert settings** in the Setup sidebar):

- **Speaker Change Pause** and **Same Speaker Pause** (milliseconds).
- Under **Advanced local rendering and batching**: **Compile Codec**, **Optimize Batch Order**,
  **Sub-batching** with **Min Sub-batch Size** and **Length Ratio**, **Max Items/Batch**, and
  **Max New Tokens**.

**Generation, Script strategy, and Prompt studio** (enable **Expert settings** in the Setup sidebar):

- **Generation**: **Baseline Response Tokens**, **Temperature**, **Top P**, **Top K**,
  **Min P**, **Presence Penalty**, **Banned Tokens**, **Merge consecutive narrator lines**.
- **Three-pass**:
  - **Step 1: text per request** (default 3,000 characters);
  - **Step 1: dialogue detection** (**Quote marks first, model for the rest** / **Quote marks only** / **Quote-aware** / **Model only**);
  - **Segment output ratio**;
  - **Step 2: lines per request** (default 25);
  - **Step 2: extra text around each request** (default 2,000, the `michel2_full`
    surrounding block; 0 reproduces the scores from before 2026-09-19);
  - per-pass **temperatures**, **Context rescue windows** and **Rescue retries per window**;
  - **Bracketed paragraphs** (under **Script strategy**): choose whether standalone `[...]`, `<...>`, `《...》`, or `【...】` paragraphs are read as narration, speech, or with the `SYSTEM` voice for the current book, plus an option to let the Step 1 model label any line `SYSTEM`.
- **Step 2 prompt preset (speaker attribution)** dropdown (each option starts with the variant name used in
  RECIPES), with the **System prompt**, **User instruction** (the pipeline fills in
  `{roster}` and `{batch}`) and **Worked example** as editable text.
  - **Save preset and Setup** and **Delete preset and save Setup**.
  - **What the model will see** shows the exact messages pass 2 would send.
  - **Reset to Defaults** reloads the `default_prompts_*.txt` files without a restart.
- **Review System Prompt** and **Review User Prompt Template**.
- **Optimize LM Studio settings**: pins the context length and parallel slots.

### 2 · Script

- **Calibre OPDS catalog** (optional): explicitly browse one configured catalog,
  preview a supported EPUB's provider metadata, capture it, then confirm import.
  Choose the imported file from existing uploads to select it. Catalog credentials
  stay in the local OS credential store; cross-origin destinations need exact
  review. See [Calibre OPDS import](docs/calibre-opds.md) for limits and recovery.
- **DOCX preview**: single-book DOCX policy v2 imports require an exact text preview
  and explicit acceptance. The original archive, derived TXT and binding receipt
  are retained separately. Unsupported Word structures are refused; ordinary
  metadata and checked style inheritance are supported within the bounded profile.
  Actual Word/LibreOffice producer output remains unqualified. Inspect retained
  DOCX files for filenames, bytes, partial groups, storage location and offline
  backup/remove guidance; inspection is metadata-only, with no deletion API.
  See [DOCX import scope](docs/docx-preview-design.md).
- **Select Book/Novel** (TXT, MD, EPUB or supported DOCX; EPUB is converted on upload), or **reuse an
  existing upload**.
- **EPUB import snapshot** (optional): inspect source/text hashes, spine order and
  extraction decisions without changing imported text. See the
  [EPUB extraction report guide](docs/epub-extraction-report.md).
- **First-person narrator**.
- **Batch Mode** for several `.txt`, `.md`, or `.epub` files (batches do not take `.docx`): sort A to Z / Z to A / 1 to 10 / 10 to 1 / reverse, and choose
  what happens **When a saved script already exists**.
- **Generate Annotated Script**, **Start over**, **Pause**, **Save snapshot**, **Cancel**,
  **Resume failed run**.
  - Options: merge duplicate character names; strip known translator front matter.
- The activity line shows `Step N (name): unit i of N — asking the model`, retries by
  attempt, a **Plan:** line with the planned model calls, and
  `ETA: about X left (Step k of 3, d of t model calls done)`.
- **Review Script (Optional)**, **Contextual Review (+/- N entries)** with a **Context Window**,
  **Find Nicknames** and **Edit aliases**.
  - Batch review offers **Discover nicknames first** and **Two-pass (forward +
    backward)**, then **Start Batch Review**.
- **Saved Scripts**: **Save Current**, **Audit**, **Load**, and delete.
- **Speaker-label review**: preview saved-reference disagreements without model calls;
  explicitly review bounded suggestions and manually save guarded aliases.
  See [speaker-label review](docs/speaker-label-review.md) for limitations.
- The manual-transport panel: **Copy prompt**, paste the reply, **Submit reply**.

### 3 · Voices

- One card per speaker, with the voice type, a preview, and the **Alias of** dropdown.
  **Hide ready** hides characters that already have a voice.
- **Generate Personas**, with:
  - the scope selector (only characters without a voice, or all characters);
  - **Save the current voices to the library first**;
  - an **Advanced** batch size;
  - with **Advanced** on, **Run one part at a time**: **1. Personas**, **2. Voice descriptions**,
    **3. Voices**. Stop after part 1 to choose voices yourself, or edit the saved descriptions
    before part 3.
- **Suggest LoRA Voices**; the candidates can be accepted with **Apply all** or rejected
  with **Dismiss**.
- **Validate & save** / **Validate & resume** for a paused persona run.
- **Style timeline** per speaker: change points from a given line, each with a new
  character style, on top of the constant identity anchor.
- **Use one voice for the whole book** (under **Advanced: narrator, personas, suggestions and book-wide voice**): pick a speaker whose voice you already set, review the preview, and apply that single voice across the whole book.
- Cleaning up the reference audio of a clone (inside the clone import dialog): adjust **Cleanup gain (1.0 = unchanged)** or check **Remove DC offset**, click **Prepare cleaned candidate**, listen to both Original and Candidate, and click **Accept cleaned candidate** to import it.
- **Series Cast**: **New**, **Save to cast**, **Apply cast**, **Apply to multiple books**.

### 4 · Editor

- Toolbar: **Render Pending**, **Play Sequence**, **Cancel** (shown while rendering), **Batch & Tools** (**Regenerate All**, **Merge to MP3**), **Editor tools**, and **Editor Keyboard Shortcuts** (`Space` to play or pause, `↑`/`↓` to navigate lines, `R` to re-render, `E` to edit text; click the badge to open the full shortcuts dialog).
- Each chunk: play; edit the speaker, text, or delivery instruction; regenerate; insert; delete.
- **Take review queue** combines saved findings and missing speech evidence, and includes **Check Voices** (drift check) and **Show only drift in table**. Use
  **Review retained takes** to compare labelled candidates, then explicitly
  **Check & restore** an eligible snapshot. Browsing does not generate or save edits.
  See [take review queue](docs/take-review-queue.md) for evidence and restoration limits.
- **Editor tools** opens collapsible panels beside the editor, including **Pronunciation** (with **Dates written like 1/2/1900 in this book** to choose Auto, US month/day/year, or UK day/month/year for ambiguous slash dates in the loaded book), **Generate by chapter** (render only the chapters you choose, with a chapter progress map), and **Repair audio by chapter and speaker** (choose a chapter and one or more speakers, preview the exact lines, and re-render only those lines).
- Inspect a line and open **Saved-line preparation preview (not historical proof)** to
  preview its saved words, normalization transformations and pronunciation decisions
  without loading a model or changing a take. Save or discard pending edits first.
  This snapshot may be outdated: refresh after line, rule, voice or settings changes. Recorded
  take input remains separately labeled under **Speech input and saved evidence**;
  missing historical input or transformation traces are not reconstructed.
  The [recorded-input inspector](docs/recorded-speech-input.md) distinguishes missing,
  invalid and stale proof and shows saved occurrence decisions with their take binding.
- In Pronunciation, load a line's occurrence rules and choose **Discover English homographs**
  to find exact occurrences of lead/read/wind using a bounded English word list.
  Meaning/example buttons do not infer the intended sense or pronunciation: enter a
  spoken replacement beside the occurrence, then choose a meaning to create an unapproved draft.
  Review, approve, preview and save explicitly through the existing occurrence editor.
  Discovery never generates audio or changes saved text/takes. The resolved TTS language
  must be English (including the default); this is not prose-language detection.
  Automatic/unsupported language is not reported as a completed scan. Matching uses the
  existing exact-spelling word boundaries, not exhaustive linguistic analysis;
  truncated results omit later occurrences.
- Expand a line's pause controls and choose **Suggest gap** to preview and confirm a
  deterministic pause. This opt-in action recognizes the exact `NARRATOR` speaker
  label and attached named-speaker tags within a detected export chapter; it does not replace explicit pauses
  (including zero or a stored null). It changes only the saved pause, not words,
  instructions, voices or raw takes. Re-merge/re-export existing audio afterward;
  no speech regeneration is needed. No suggestion is a claim of better delivery.
- Render modes:
  - **Render Pending** renders only what is missing, in sub-batches;
  - **Regenerate All** re-renders everything.
  - Both respect the GPU lock.

### 5 · Result

- Your audiobook, with play, MP3 download, and **Download All (zip)** (MP3 and M4B in one zip).
- **Send to Audiobookshelf (manual)**: save a server URL and OS-keyring API key, pick a library and folder, preview the destination, send a finished MP3 or M4B export, and verify delivery.
- **Export to Audacity**.
- **M4B Export Options** and **Export M4B**: **Source metadata and cover suggestions** (review captured EPUB title, author, and cover before applying), plus **Title**, **Author**, **Narrator**, **Year**, **Description**,
  **Cover Image**, **Per-chunk chapters**.
- **Chapter-by-Chapter Export** (**Export chapters**): **Filename template**, **Number padding**, **Format**, **Book
  name**, **Series name**, **Volume**, **Chapters (optional)**, **Per-chunk**,
  **Changed only**, **Require ready**, **Preview names**, and presets.
- **Cancel Merge**.

### Designer

**Voice Description**, **Sample Text**, **Generate Preview**, **Voice Name**, **Save
Voice**. Saved voices appear as clone references in the Voices tab and can be edited in
place.

### Preparer

Turns an audiobook into aligned (audio, text) pairs for training a voice.

- **Select Audio File**, or **Batch Mode** for several. For an audiobook, use a WAV file.
- **Source Text** (EPUB/TXT), **Source Threshold**, **Keep unaligned chunks**,
  **Source Start Word / Text**, **Disable auto-anchor**.
- **Chunk Size**, **Min Chunk Duration**, **Resume from dataset_temp/**.
- **LLM enrichment**: speaker attribution, narration style and emotional tone, using an
  **Enrichment LLM Model Path**.
- **Language**: the installed speech models know only English. Another language needs one more
  model file: see [Other languages](docs/guides/PREPARER_GUIDE.md#other-languages).
- **Confidence**, **Min SNR**, **Speaker Diarization** (needs a **Hugging Face Token** and the
  package pyannote.audio, which Install adds only on Linux with an AMD card).

See [PREPARER_GUIDE.md](docs/guides/PREPARER_GUIDE.md).

### Dataset

**New Dataset**, **Add Row**, **Generate Pending** / **Regen All** (renders each row with
the **Root Voice Description**, **Global Seed** and a reference sample), **Import /
Export JSON**, **Save as Training Dataset**.

### Training

- **Upload ZIP** or **Build New Dataset**.
- **Adapter Name**, **Dataset**, **Epochs**, **Learning Rate**, **Batch Size**, **LoRA
  Rank**, **LoRA Alpha**, **Grad Accum Steps**, **Language**; then **Start Training**.
- Trained adapters are listed with a test **Generate** (**Adapter**, **Text**,
  **Instruct**), comparison and blind-review views, and promotion with a rollback receipt.

### Voice Lab

The whole-library pipeline:

- **Input folder** (one subfolder per narrator) and **EPUB search folders**.
- Stages:
  - **Quality**: a warning-only audit of clip health and duplicates;
  - **Train**: one LoRA per deduplicated voice, with **Target loss**, **Max epochs**
    and **LoRA rank**;
  - **Profile**: acoustic and LLM voice descriptions, with a **Profiler model**;
  - **Name**: a descriptive slug, with a dry-run preview before renaming.
- **Inspect**, **Run Pipeline**, **Pause**, **Cancel**, and copy/download of diagnostics.

See [lora.md](docs/guides/lora.md) and [BATCH_PROCESSOR_GUIDE.md](docs/guides/BATCH_PROCESSOR_GUIDE.md).

### Reports

- **Runs**: history with artifacts.
- **Review Checkpoints**.
- **Reports**: rendered views, with **Explain this report** to ask your configured LLM for a plain-language explanation of the selected report.
- **Benchmark**: **Preflight** / **Start** / **Cancel** a manifest (`stage`, `targets`,
  `fixtures`, `settings`) for the environment, LLM, TTS and training benchmarks.

</details>

## Screenshots

| | |
|---|---|
| <img width="100%" src="docs/screenshots/setup.png" alt="Setup tab"> | <img width="100%" src="docs/screenshots/script.png" alt="Script tab"> |
| <img width="100%" src="docs/screenshots/voices.png" alt="Voices tab"> | <img width="100%" src="docs/screenshots/editor.png" alt="Editor tab"> |

---

## Features

### Understanding the book (script intelligence)

- **Any OpenAI-compatible LLM**: llama.cpp (the measured setup), LM Studio, Ollama, or
  DeepSeek/OpenAI-style APIs, with two saved profiles and automatic failover between them.
- **Three passes over the text**:
  1. split the text into narration and spoken lines (by quote marks or by the model);
  2. give each spoken line a speaker from the book's cast list, using the surrounding text;
  3. write a delivery instruction for every line.

  Each pass has its own temperature and request size.
- **Measured prompt variants**: choose the attribution prompt in Setup. The dropdown uses
  the same names as RECIPES, and the text is editable. `michel2_full` is the default. The
  newer `michel2_spoken` asks the model about the spoken lines only; on Qwen3-14B without an
  adapter it scored 6.5 points higher with about 3× less step-2 time
  ([details](docs/features/spoken-only-attribution.md)). Other models are not measured yet,
  and an attribution adapter should keep the prompt it was trained on.
- **Review pass**: a second LLM pass that:
  - moves attribution tags ("she said") out of dialogue into separate NARRATOR entries without dropping words;
  - splits narration that was wrongly given to a character;
  - merges narrator lines that were split too finely;
  - checks the delivery instructions.

  It can look at ±N neighbouring lines, and can run across a whole series with nickname
  discovery and a two-pass (forward, then backward) option. An opt-in **labels-only** mode
  returns only speakers and delivery notes and never retypes the text, so a changed comma
  cannot throw away a batch's speaker fixes; it cannot split or merge lines
  ([details](docs/features/labels-only-review.md)).
- **Consistent characters**: merges duplicate character names, remembers every alias a
  character has been called, handles first-person narrators, strips translators' front
  matter, and repairs garbled text encodings.
- **Recovery**: a checkpoint after every pass, resume after a power cut, pause instead of
  failing when API retries run out, save the finished part as a snapshot, and start over
  without losing your settings.

### Voices

- **Built-in Qwen3-TTS**: no separate server needed; a pool of external Gradio servers
  is also supported for CustomVoice and Clone. Voice Design and LoRA require
  local TTS mode; external mode reports an unsupported-voice error before model loading.
- **Six voice types in Voices** (backed by CustomVoice, Base, and VoiceDesign models):
  - **Custom voice**: 9 presets that follow delivery instructions;
  - **Built-in LoRA voice**: shipped trained voice adapters;
  - **Clone voice**: from a 3–30 second reference recording (7–15 seconds recommended for stability), with its rights recorded on import;
  - **LoRA voice**: your trained voice adapters;
  - **Voice Design**: from a text description;
  - **Character ensemble**: combines member voices for a group speaking together.
- **Identity anchor and style timeline**: a fixed description per speaker that delivery
  instructions cannot override, plus change points where a character should sound
  different from a given line onward.
- **Persona generation**: the LLM describes each character, Voice Design renders a
  reference, and a clone voice is assigned. By default it only fills in missing voices.
- **Batch rendering**: sub-batches grouped by length, scheduling that respects GPU
  memory, and optional `torch.compile` for the codec. 3–6× faster than real time on a
  mid-range card.
- **Drift check**: rendered chunks are compared with their speaker's reference and
  flagged if they wandered.
- **Ten languages**: English, Chinese, French, German, Italian, Japanese, Korean,
  Portuguese, Russian, Spanish, or auto-detect.

### Editing and export

- **Chunk editor** with selective regeneration, a filter for drifted chunks, and
  sequence playback.
- **Natural pauses** between and within speakers, and **dead-air trimming** when chunks
  are joined.
- **Combined MP3 (128 kbps)**, per-line voice files, **chapter export** with filename
  templates, a multi-track **Audacity** package, and **M4B** with chapters.

### Voice Lab and tools

- **Preparer**: an audiobook plus its EPUB/TXT become aligned (audio, text) pairs, with
  optional LLM enrichment (speaker, narration style, emotional tone).
- **Dataset Builder** and **LoRA Training** tabs for one voice; batch training,
  deduplication, profiling and naming for a whole library.
- **Blind evaluation** of voice adapters: compare, promote, and roll back with a receipt.
- **Reports**: run history, review checkpoints and benchmark manifests.

### What this fork adds to upstream Alexandria

In the order you meet them in the app:

- **Three-pass script generation** (split, attribute, instruct). The text per request,
  lines per request and surrounding context of each pass are all set in Setup; each
  pass is checkpointed, resumable and pausable.
- **Attribution prompt variants** in Setup (`default`, `michel`, `michel2`,
  `michel2_full`, `michel2_shot`). Each was measured on the same labelled books, and the
  prompt text you see is exactly what is sent; you can edit it and save it as a preset.
- **First-class reasoning models**:
  - a reasoning-effort setting reaches every LLM call;
  - every request carries a JSON schema;
  - reasoning tokens are counted from the trace when the server does not report them;
  - the retry limit follows the configured token budget.

  You no longer need to ban `<think>`.
- **LLM profiles**: a local and a remote profile, each with its own URL, key (or
  `env:NAME`), model, timeouts, retry/backoff policy, custom headers and request body.
  - Failover to the other profile when one gives up.
  - A flag for whether the LLM uses this machine's GPU, so audio can render while a
    hosted model annotates.
  - A **manual transport** where you are the model: the app writes each request to a
    file and waits for your reply.
- **Pass-1 dialogue detection**: Quote marks first, model for the rest / Quote marks only / Quote-aware / Model only.
- **Script tab progress**: an activity line saying what the run is waiting on, retries by
  attempt, and a time-left estimate from the pipeline itself; plus Start over, Save
  snapshot, and a Pause button that is greyed out on Windows instead of failing on every
  click.
- **Voices**:
  - generate personas or suggest LoRA voices for *only the characters without a voice
    yet*, saving the current voices to the library first;
  - a per-speaker **identity anchor** so delivery instructions cannot change the voice's
    character, with **change points** ("from this line, this character sounds older");
  - series casts and a voice library;
  - nickname discovery;
  - clone-reference imports with their transcript, source and rights basis recorded.
- **Editor**: chunks are flagged when their audio drifted from the speaker's voice;
  dead air is trimmed when chunks are joined.
- **Export**: 128 kbps MP3, chapter-by-chapter export with filename templates, an
  Audacity package, and chaptered M4B.
- **Voice Lab**: an audiobook in, a named LoRA voice out. It runs Preparer (alignment plus
  optional LLM enrichment), then dedup, batch LoRA training, profiling, and naming, every
  stage inside the app's own environment.
- **Reports tab**: run history, review checkpoints, and the benchmark harness
  (environment · LLM · TTS · training) with a manifest.
- **Attribution adapters** served through `llama-server --lora`, trained on rights-clean
  data, and released on Hugging Face with cards that say what was and was not measured.
- **Measurement discipline**: `GOALS.md`, `RECIPES.md`, a results index that is rebuilt
  rather than merged, provenance on every artifact, a release verifier, and a checked-in
  [unit-test inventory](app/tests/unit_test_inventory.json) that `ready.sh` refreshes.

## How it works

<img src="docs/architecture.png" alt="Alexandria Audiobook2 architecture: browser client, FastAPI app, script intelligence pipeline, LLM provider layer, core runtime, cast and voice system, speech generation, Voice Lab tooling, mastering and delivery, runtime data directory" width="100%" />

The strip along the top is the path a book takes:

1. upload and repair the source;
2. preflight checks and normalisation;
3. **pass 1: split** into narration and dialogue;
4. **pass 2: attribute** each line to a speaker;
5. **pass 3: add delivery instructions**;
6. quality gates and recovery;
7. review, and keeping each character's identity stable;
8. assign a cast and voice candidates;
9. batch speech generation and validation;
10. edit, merge and export.

The boxes below the strip are the code that does each step. The editable source is
[`docs/architecture.drawio.svg`](docs/architecture.drawio.svg).

---

## Results at a glance

Every number here comes from a fixed test set with a paired control, and names that test
set. They are benchmark results, not guarantees about your book. The full history of
earlier tables is in [docs/results/attribution-history.md](docs/results/attribution-history.md).

The two test sets used most:

- **Four-book fixture**: 768 dialogue lines from four translated Japanese light novels,
  each labelled with its speaker, scored through the app's own three-pass pipeline at
  temperature 0 with a JSON schema.
- **Nine-novel PDNC panel**: 2,655 lines from nine public-domain English novels in the
  Project Dialogism Novel Corpus, 40 windows per novel.

### Who says which line: attribution accuracy

The shape of the prompt is the biggest single improvement this project found. The
`michel2_full` variant (after Michel et al.; it adds a block of about 2,000 characters of
surrounding text to each request) wins on every model measured. Base models, no adapter,
reasoning low, four-book fixture (RECIPES §"Prompt variants × bases", 2026-09-18):

| model | file | `default` prompt | `michel2_full` | notes |
|---|---:|---:|---:|---|
| DeepSeek v4-pro (API, thinking off) | — | 91.1 | **94.9** | thinking low (8k): **95.4**, the cloud ceiling; about $0.50–0.75 per run of the fixture |
| Qwen3.8-27B UD-Q4_K_M | 16.5 GB | 82.9 | 89.8 | `michel2` **90.9**, the best local result |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 22.4 GB | — | **89.6** | IQ3_XXS (13.2 GB) and IQ2_XXS (10.8 GB) score 91.6 / 90.5 on the nine novels |
| Muse-Glimmer-30B UD-Q3_K_XL | 13.4 GB | 81.5 | **90.5** | the shipped base; `michel2` 86.6; without reasoning 72.1 |
| Qwen3-14B Q4_K_M | 9.0 GB | 66.1 | **82.0** | +16 from the prompt alone, the largest gain of any model |
| Qwen3.5-9B / Qwen3-8B Q4_K_M | 5–6 GB | 62.6 / 60.8 | **74.9 / 77.0** | post-#616 prompt; both collapse on the hardest book |

Other reference points:

- **Muse quant comparison** (nine novels, base only): **93.33%** at Q3 and **94.61%** at
  Q4. See the [full comparison](docs/results/muse-quant-baselines.md).
- **DeepSeek v4-pro** on the nine novels: **98.0%** (96.7% before the 2026-09-28 rescore), answering every line.
- **Nemotron 3 Ultra** (paid OpenRouter, base only, per book): 96.7% *Mansfield Park*,
  97.6% *Northanger Abbey*, 97.1% *Persuasion*, 85.3% *The Sign of the Four*, 87.3%
  *The Sun Also Rises*. These are single-book API baselines, not a pooled score; the
  provider-routing caveat is in
  [RECIPES.md](RECIPES.md#september-22-follow-up-low-quant-adapter-and-nemotron-api-baselines).

**Local vs cloud** (goal 4.2: the best local model as a share of DeepSeek's score):

- Four-book fixture: **97.3% / 97.5% / 94.5% / 92.9%** per book. Two books are outside
  the 5% band the goal asks for.
- All 28 PDNC novels: the best local model, Qwen3.8-27B UD-Q3_K_XL, is within 5% on
  **20 of 28** books. The misses are being re-measured at 40 windows per book.

### Which model for your card

Nine novels, 2,655 lines, `michel2_full`, reasoning low. The full ladder and the
reasoning behind it: [Which model for your card](docs/wiki/Which-Model-For-Your-Card.md).

| your card | typical cards | run this | file | base accuracy | load the adapter? |
|---|---|---|---:|---:|---|
| 32 / 24 / 16 GB | RTX 5090, 4090, 3090, 5080, 5070 Ti, RX 9070 XT | Qwen3.8-27B UD-Q3_K_XL | 12.5 GB | **95.2%** | **yes**: +1.0 on the novels it never trained on (p=0.004) |
| 12 GB | RTX 5070, Arc B580 | Qwen3.8-27B Q2_K_XL | 9.4 GB | **93.7%** | no: no gain at this quant |
| 8 GB | RX 9060 XT 8 GB, RTX 5060 | Qwen3.8-27B UD-IQ2_XXS | 6.9 GB | 88.7% | **yes**: +1.3 (p=0.045) |
| 6 GB | GTX 1660, RTX 2060, laptops | Qwen3-8B Q4_K_M | 4.7 GB | **77.0%** *(four-book)* | **yes**: +5.3 four-book, +6.2 on the nine novels |
| no usable GPU | — | a hosted model, or the manual transport | — | **94.9–95.4%** *(four-book)* | n/a |

What the measurements say about choosing:

- **16 GB is the sweet spot; more memory does not help.** A 5090 runs the same 12.5 GB
  file to the same 95.2%.
- **Q3_K_XL beats Q4_K_M on Qwen3.8** (95.2 vs 94.9) for 3 GB less, so don't pay for Q4.
- **A small quant of a big model beats a big quant of a small model.** Qwen3.8-27B at
  IQ2_XXS (6.9 GB) scores 88.7%; Qwen3-14B at Q4_K_M (9.0 GB) scores 84.3%.
- **Context length, not file size, decides whether a model fits.** The same 5.4 GB model
  was reported at 5.1 GB with `-c 4096` and 11.3 GB with `-c 32768`. These are
  model-specific measurements, not a sizing rule. See the
  [context-size guide](docs/wiki/Setup-and-Serving.md#choosing-a-context-size) for workload
  and response-budget limits; 8k is not enough for every request.
- **If speed matters more than the last few points**, Qwen3.6-35B-A3B runs about as fast
  as an 8B model (about 20 s per window) while scoring about 11 points higher; see the
  [speed table](docs/wiki/Which-Model-For-Your-Card.md).

### Adapters

LoRA adapters for the attribution task, trained only on rights-clean data: public-domain
PDNC novels, RiQuA, and public-domain (CC0) play scripts rendered as prose. There is no
light-novel text in them. They are public on the Hub:
[Om22s/alexandria-qwen3-attribution](https://huggingface.co/Om22s/alexandria-qwen3-attribution).
How to load one: [ATTRIBUTION_ADAPTER_SETUP.md](docs/guides/ATTRIBUTION_ADAPTER_SETUP.md).

**An adapter helps most when the base model is struggling.** Measured across four model
families:

- Below about 35% base accuracy, an adapter is worth **+57 to +62 points**. It restores
  the model's ability to answer at all (Muse IQ2_XXS, on two vendors' GPUs).
- Between 85% and 90%, it is worth **+1 to +4**, often not significant.
- **Above about 90%, it moves by a point or two either way. Measure it on its own prompt.**
  The A3B window25 adapter costs 2.1 at Q4_K_XL; the Muse window25b adapter gains 1.1 at Q4_K_M
  on its training prompt (the −1.1 once quoted came from serving it on older prompt text).

So load one where the base is visibly failing (blank replies, malformed JSON, wrong
numbers of entries), not to chase a few points on a model that already works.

Current verdicts, nine held-out novels unless noted (after the 2026-09-28 rescore,
RECIPES §"Rescored 2026-09-28"):

| adapter | where to load it | measured gain |
|---|---|---|
| Qwen3-8B window25 (`michel2v2`) | Q4_K_M and Q3_K_XL | **+6.2** (Q4_K_M), **+9.0** (Q3_K_XL) |
| Qwen3.8-27B (`michel2v1`) | Q4_K_M, Q3_K_XL, IQ2_XXS, not Q2_K_XL | **+1.0 to +1.3** on the eight novels it did not train on |
| Qwen3.6-35B-A3B window25 (`michel2v2`) | **IQ1_M only** | +1.5 at IQ1_M; flat at IQ2_XXS/IQ3_XXS; **−2.1 at Q4_K_XL** |
| Muse-Glimmer-30B window25 | IQ2_XXS, where the base cannot keep the JSON format | **+61.9** (four-book); flat at IQ3; −1.0 at Q4_K_M |
| Qwen3-14B rights-clean (`attrv1`) | only with the `default` prompt | +8.6 four-book under `default`; no gain under `michel2_full` |

- An adapter belongs to the prompt it was trained on: serve `attrv1` adapters with
  `default`, and `michel2` adapters with `michel2_full`.
- Always quote the test set: the Muse window25 adapter's +4.3 on the four-book IQ3 cells
  does **not** replicate on the nine novels (+0.3, p=0.489).

### Voices: measured against a human reading

| goal | measure | result |
|---|---|---|
| 2.1 speaker similarity | ECAPA cosine between the generated voice and the human reading, as a % of the same narrator's own consistency | English clone 93% (LJSpeech) / 86% (a second reader); Japanese 98%; Chinese blocked until goal 2.2's anchor repair is re-measured. Target 95%. |
| 2.8 a voice stays the same voice | semitone drift of a CustomVoice narrator over 120 lines, against an anchor of its first lines | instructions as written **3.49 st**; with a per-speaker identity anchor **2.53 st** (ECAPA 0.737 to 0.771). A full-book run is queued. |
| 2.9 pitch-carried meaning | Japanese accent-nucleus high-to-low drop realised, morae aligned with CTC | human readers 72.6%, clone 74.4%, LoRA 71.2%. Synthesis matches the human rate |
| dead air | leading silence on LoRA-voice lines | median 310–340 ms, 4–5% of a book; trimmed when chunks are joined (−45 dBFS, 40/80 ms kept) |
| pass 1 dialogue detection | quote-mark splitter on all 28 PDNC novels | 99.84% span recall, 94.89% precision. No model call needed to split quoted English |

Goals met and kept in place by a test (GOALS Part II): the selection gap is closed, every
generated file is real audio, one character has one voice for Custom, Clone, LoRA and
built-in voices (Voice Design draws a new voice per line by design), output is reproducible
with a pinned seed on seeded TTS paths (the Designer preview's seed plumbing is tested;
byte identity is not measured there, and the Designer form has no seed control),
generation is faster than real time, nothing unspeakable reaches the TTS,
foreign words are said as foreign words, and the measurement-integrity rules 6.1–6.4 hold.

---

## Recommended LLM models

Every row is measured on the four-book fixture (768 lines) with the app's pipeline at
temperature 0 and a JSON schema, and with reasoning low (1,024-token budget) where the
model reasons (RECIPES §"Prompt variants × bases", 2026-09-18). "Best variant" is the
attribution prompt to pick in Setup.

| model | file size | card it fits (file + context) | best variant | score | good for |
|---|---|---:|---|---:|---|
| DeepSeek v4-pro (hosted API) | — | none | `michel2_full`, thinking low 8k | **95.4** | the ceiling; about $0.50–0.75 for a fixture-sized book |
| Qwen3.8-27B UD-Q4_K_M | 16.5 GB | 24 GB | `michel2` | **90.9** | the best local model; the worked example (`michel2_shot`) gives the best score on the hardest book (94.4) |
| Qwen3.6-35B-A3B UD-Q4_K_XL / IQ3_XXS / IQ2_XXS | 22.4 / 13.2 / 10.8 GB | 24 / 16 / 16 GB | `michel2_full` | 89.6 four-book; 91.6 / 90.5 nine-novel at IQ3 / IQ2 | speed: fits a 16 GB card at IQ3 or IQ2 (with `--n-cpu-moe` offloading some experts) and stays within a point of Q4 |
| Muse-Glimmer-30B UD-Q3_K_XL | 13.4 GB | 16 GB | `michel2_full` | **90.5** | strong, but serve it with reasoning on and the deepseek reasoning format, and never with `--skip-chat-parsing` |
| Qwen3-14B Q4_K_M | 9.0 GB | 12 GB | `michel2_full` | 82.0 | +16 from the prompt; the rights-clean adapter adds +8.6 on top under the `default` prompt |
| Qwen3.5-9B / Qwen3-8B Q4_K_M | 5–6 GB | 8 GB | `michel2_full` | ~72 | the 8 GB option; both collapse on the hardest book (47 / 62) |

Rules that held on every model:

- `michel2_full` ≥ `michel2` ≥ `michel` ≥ `default`. The one exception is Qwen3.8, where
  `michel2` beats `michel2_full` by a point. The surrounding-text block is the biggest
  single step.
- The worked example (`michel2_shot`) never helps, except on Qwen3.8.
- **An adapter trained on one prompt loses under another.** Serve the rights-clean
  Qwen3-14B adapter with `default`, and the `michel2` adapters with `michel2_full`.
- Reasoning low with a server-side budget beats reasoning off on every model that
  reasons. Medium and high budgets were no better (+8.1 / +8.6 / +8.8 at 512 / 1024 /
  2048 tokens for the adapter cell). Don't ban `<think>`.
- Temperature 0 is deterministic on an idle GPU: a repeat run gives the same answer on
  every line. Any "noise" you see comes from another job sharing the card.

## Performance

Measured one job at a time under the GPU lock, on an RX 9070 XT (16 GB, ROCm), unless
stated otherwise:

| work | rate |
|---|---|
| batch speech rendering, CustomVoice | 3–6× real time |
| LoRA voice retrain, one adapter (200 clips) | about 5.4 min |
| identity gate, one adapter | 2.0–2.7 min |
| three-pass attribution of a 40-window novel slice, local A3B IQ2/IQ3 at reasoning low | about 30–50 min per novel |
| Qwen3-14B Q4_K_M in llama.cpp, fully on the card | about 32 tokens/s |
| full unit-test suite (CPU, more than 28,000 tests) | runs across 8 Linux CI shards with 4 workers each |

**Batch settings:** raise Parallel Workers as far as memory allows, Sub-batching on, and
Compile Codec on for long books (30–60 s warm-up, then 3–4× faster decoding). Measured on the
RX 9070 XT (48 lines, CustomVoice, production batch path, codec not compiled), speed was still
rising at 16:

| Parallel Workers | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| × real time | 1.20 | 1.56 | 2.24 | 2.78 | 3.93 |
| peak allocated (`torch`, 48-line sample) | 4.6 GB | 5.1 GB | 5.9 GB | 5.7 GB | 6.8 GB |

Those peaks are `torch.cuda.max_memory_allocated()` on that 48-line sample (4 lines on an
NVIDIA L4 reached 5.08 GB). Long lines pad shorter lines in the same batch, so
**Auto-Configure** plans from `app/tts_vram_benchmark.py` on mixed-length 40–500 character
chunks on the RX 9070 XT (codec not compiled), where the model takes about 4.2–4.3 GB loaded
in `bfloat16` and 4-, 8-, and 16-line batches peak at about **7.3, 9.6, and 11.8 GB**
allocated. PyTorch reserved memory and driver totals (`nvidia-smi` or `rocm-smi`) are higher.

**ROCm notes:**

- The app applies RDNA-specific settings itself (`device_utils.enable_rocm_optimizations`).
- AMD APUs run speech in fp32.
- For the LLM, ROCm is about 11% faster than Vulkan on RDNA4, and KV-cache quantisation
  is what lets a 27B model fit next to the TTS on 16 GB.
- **Never install the PyPI `llama-cpp-python` wheel over the HIP build the installer
  makes.** It is CPU-only and silently replaces the GPU build.

## Script format

An annotated script is a JSON array. Each entry is one line the TTS will speak:

```json
[
  {"speaker": "NARRATOR", "text": "The rain had not stopped for three days.", "instruct": "Low, steady, unhurried."},
  {"speaker": "MARA", "text": "We should turn back.", "instruct": "Tense, quiet, near a whisper."},
  {"speaker": "TOMAS", "text": "Not yet.", "instruct": "Flat, resolved."}
]
```

- **`speaker`** is `NARRATOR` or an uppercase character name from the cast list.
  `UNKNOWN` means the model could not tell; the review pass and aliases clean these up.
- **`text`** is exactly what is spoken.
  - Attribution tags ("she said") are narration, not dialogue.
  - Quote marks are dropped: the speaker field records that a line is speech, not the
    punctuation.
- **`instruct`** is the delivery direction written by pass 3. The Voices tab's identity
  anchor is added at render time, so an instruction cannot change who the voice is.

### Non-verbal sounds

Pass 3 writes sounds as pronounceable text ("Ahh!", "Mmm…", "Haha!") with a matching
instruction, and the TTS speaks them. Nothing unspeakable, such as bare tags or pictographic kana,
reaches the speech engine (goal 5.1).

## Output files

The mutable data root is the **repository root**, not `app/`: `DATA_DIR =
get_runtime_data_dir(ROOT_DIR)` in `app/core.py`. With `ALEXANDRIA_DATA_DIR` unset, the
scripts, exports, render state and operational records below are written next to the
checkout. Setting `ALEXANDRIA_DATA_DIR` relocates all of them under that directory.
Two paths keep their historical `app/` placement only while the data root is the
repository root, `app/config.json` and `app/uploads/`, and move under a configured
data root too (`app/utils.py:get_app_storage_path`).

Paths below are relative to the data root unless noted:

| path | contents |
|---|---|
| `uploads/` (`app/uploads/` by default) | the books you uploaded (reusable) |
| `config.json` (`app/config.json` by default) | saved settings; a legacy `app/` location only when no data root is configured |
| `annotated_script.json`, `voice_config.json`, `character_aliases.json` | the active book, its voices and its aliases |
| `scripts/<name>.json` + `<name>.voice_config.json` | the saved-script library |
| `voice_library.json` | casts |
| `chunks.json` | the render state of the active book |
| `voicelines/` | one WAV/MP3 per chunk |
| `cloned_audiobook.mp3` | the merged audiobook (128 kbps) |
| `audiobook.m4b` | the chaptered M4B |
| `chapter_exports/` | chapter files from the template exporter, plus a zip |
| `manual_llm/pending.json` / `response.json` | the manual-transport mailbox |
| `lora_models/`, `lora_datasets/`, `designed_voices/`, `clone_voices/`, `builtin_lora/` | model assets (built-in adapters ship read-only in the repo) |
| `logs/api/`, `logs/review_responses.log`, `reports/` | operational records; run history is served by `/api/runs` |
| `ab_test_runtime/experiments/` (repository root, not the data root) | every measurement artifact, indexed in `RESULTS_INDEX.md` |

With the default data root, that puts `scripts/`, `cloned_audiobook.mp3`, `audiobook.m4b`,
`chapter_exports/` and `voicelines/` at the repository root.

## Prompt customization

Each of the three passes reads a prompt file in `app/`, while the review pass reads `review_prompts.txt` at the repository root:

- `app/default_prompts_segment.txt`, `app/default_prompts_attribute.txt`,
  `app/default_prompts_instruct.txt`: each is a system message, then `---SEPARATOR---`,
  then a user message with `{roster}` and `{batch}` placeholders.
- `review_prompts.txt` (repository root): used by the review pass.

How to change them:

- **Variants**: `app/attribution_prompt_variants.py` defines how each attribution variant
  reshapes the request (the `michel2_full` surrounding block, the `michel2_shot` worked
  example, and so on). The Setup dropdown selects one, and the text shown is what will be
  sent.
- **Presets**: edit the text in Setup and click **Save preset and Setup**. Presets are stored in
  `config.json` and survive restarts. **Reset to Defaults** reloads the files without a
  restart.
- **What the model will see**: shows the exact system and user messages pass 2 would
  send with the current settings (`POST /api/prompts/attribution_preview`).
- **Changing the prompt changes the measurement.** A score in RECIPES belongs to its
  variant, and an adapter belongs to the prompt it was trained on.

## Troubleshooting

### Pinokio reports an incomplete Whisper installation

Open **Repair bundled Whisper installation** and inspect the install log if the
retry fails. If Pinokio still shows the installer running after an error, stop
that installer before retrying. The launcher keeps an incomplete attempt marked until the pinned
source and model are verified and the built `whisper-cli` passes a startup
check. It retains the existing app environment and book data. If the log reports
a model checksum mismatch or a modified or unpinned `whisper.cpp` source tree,
preserve those files and move the affected model or source directory aside before
retrying; the installer does not silently overwrite them. The menu's lightweight
file check does not itself verify the checksum of a legacy installation.

### Pinokio does not reach "Open Web UI"

`start.js` waits for Alexandria to print its web address. Import errors, port conflicts,
Python tracebacks and FastAPI startup failures now stop the launcher visibly, instead of
leaving the sidebar stuck on **Starting**.

1. Open **Terminal** next to the running or failed Start entry and read the first
   traceback or startup error. The navbar build label shows which revision is actually
   running; hover over it for the Python and package versions.
2. Open Pinokio's **Logs** page and select the latest Alexandria session. Its **Get Help**
   report bundles the related launcher logs and system details, with Pinokio's
   usual redaction of secrets and paths, ready to share.
3. To read the files directly:
   - the current launcher log is `logs/api/start.js/latest`, with timestamped runs beside it;
   - `logs/sessions/` groups related install, start and helper runs;
   - app task logs (script generation, review, audio) are in `logs/api/*-latest.log`.
4. Fix the first startup error, then stop and start the existing `start.js` entry. Do not
   launch a second copy to get around an "address already in use" error.
   - `env_doctor.py` reports the two most common causes: a missing `app/env`, or a torch
     that a later install replaced with a CPU-only build.

The launcher picks a free port through Pinokio and binds Alexandria to `127.0.0.1`; you
do not need to set a port.

### Script generation says "Idle" for a long time

Read the activity line under Generate. It names the step, the unit, the attempt, and what
it is waiting on (the model, a rate-limit backoff, a retry).

- If it has said nothing for minutes, the LLM server has stopped answering. Test it
  from Setup.
- A run paused by setting **When retries run out** to **pause** waits for you to click Resume.

### Pause is greyed out

On Windows the app cannot suspend the worker process, so Pause is disabled instead of
failing on every click. Cancel and Resume failed run still work.

### Script generation fails

- **The model answered outside the JSON format.** Pick a model from the
  [recommended table](#recommended-llm-models), keep the schema on, and set reasoning to
  low. `logs/review_responses.log` shows the exact reply.
- **Context length.** Check the server error and prompt/output token counts. If the complete
  request exceeds the loaded context, reduce request size or choose a larger context that
  fits your model and VRAM. 8k is not inherently faulty, and 32k is not always safe; see
  [context sizing](docs/wiki/Setup-and-Serving.md#choosing-a-context-size).
- **No API at all.** Set **How requests are sent** to `manual` and answer the prompts
  yourself from the Script tab panel.

### Model download fails or is slow

The TTS weights come from Hugging Face on the first render. A proxy or a half-finished
download shows up as a stall at 0%. Delete the partial file in the Hugging Face cache and
try again; `download_model.py` fetches the weights outside the app.

### Speech generation fails

- Check `logs/api/audio-latest.log`. The first traceback is the real one.
- AMD APU: the app uses fp32 automatically; if you forced `bf16`, remove it.
- A merged voice adapter that "stops talking" (goal 2.3) is a defect in the trained voice.
  The identity gate catches it before promotion; use a shipped preset for that character
  meanwhile.

### Batch generation is slow

- Turn Compile Codec and Sub-batching on, and raise Parallel Workers as far as your GPU
  memory allows. The first batch includes model loading and compile warm-up.
- An LLM on the same card halves what the TTS can use. If you use a hosted LLM, mark it as
  not on this GPU.

### Out of memory

Lower Parallel Workers and Max Items/Batch. The memory check refuses to start a batch it
cannot fit, so an out-of-memory error in the middle of a run usually means another
process took the card after the check.

### Broken or tiny MP3 files (428 bytes)

ffmpeg is missing or not on the PATH. The installer builds it into the environment, so a
428-byte file means the app is running outside `app/env`. Every generated file is checked
(goal 3.2), and the Editor flags the chunk.

### Audio quality

- Clone references shorter than about 7 seconds make an unstable voice (a finding from
  goal 2.2); the import check now normalises and measures them.
- Instructions that describe the voice itself ("deep", "raspy") fight the chosen voice.
  The identity anchor removes those words; an audit found them in 1–4% of instructions.

### Garbled or missing characters in the text

Source repair on upload fixes common encoding problems. For a book that still shows `â€™`,
correct the line in the **Editor**. Pictographic kana and other unspeakable
characters are deliberately removed before the TTS (goal 5.1).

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

[Interrupted book saves and switches](docs/guides/BOOK_SWITCH_RECOVERY.md) covers every crash
state and exit code.

## API reference

<details>
<summary>Advanced: HTTP examples, authentication, and the full HTTP route reference</summary>

Every action in the interface is an HTTP call. The route tables below are generated from
the checked-in API contract in `app/api_contract/routes.json` and the route docstrings.

### Authentication (optional)

By default the app has **no authentication** and binds to `127.0.0.1`. If you expose it
beyond your own machine, such as when Docker binds `0.0.0.0` or you use a tunnel or reverse proxy,
turn on HTTP Basic Auth:

```bash
export ALEXANDRIA_AUTH_PASSWORD=your-secret       # turns the password check on
export ALEXANDRIA_AUTH_USERNAME=alexandria        # optional
```

Every request must then carry the credentials:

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

`GET /api/config` never returns API keys; they are redacted.

### Requests from other sites

Whether or not auth is on, the app refuses two kinds of request a web page you visit could
otherwise make to it:

- **A changing request (POST, PUT, PATCH, DELETE) from another site** gets `403`. Requests
  from the app's own page, from `localhost` / `*.localhost` (Pinokio's proxy), and from
  loopback or private-network IPs are allowed. So are clients that send no `Origin` or
  `Referer` at all, such as curl and scripts.
- **A request whose `Host` is an unknown domain name** (DNS rebinding) gets `400`. IP
  addresses, `localhost`, `*.localhost` and names without a dot (`mybox`) are allowed.

If you reach the app some other way, list it:

```bash
export ALEXANDRIA_ALLOWED_HOSTS=audiobooks.example.com          # a hostname you browse to
export ALEXANDRIA_ALLOWED_ORIGINS=https://audiobooks.example.com # a page that calls the API
```

`CORS_ORIGINS` origins are allowed too.

### The core flow, by hand

```bash
BASE=http://localhost:4200
# 1. upload a book (it becomes the active book) and start the three passes
curl -s -X POST $BASE/api/upload -F "file=@book.txt"
curl -s -X POST $BASE/api/generate_script -H 'Content-Type: application/json' -d '{}'
# 2. follow its progress
curl -s $BASE/api/status/eta            # {"task": "script", "elapsed_seconds": ..., "eta_seconds": ..., "fraction": ...}
curl -s $BASE/api/status/script | python -m json.tool | tail -20
# 3. voices
curl -s $BASE/api/voices
curl -s -X POST $BASE/api/generate_personas -H 'Content-Type: application/json' -d '{"new_only": true}'
# 4. render and merge
curl -s -X POST $BASE/api/generate_batch
curl -s -X POST $BASE/api/merge
# 5. download the result
curl -s -o audiobook.mp3 $BASE/api/audiobook
```

```python
import requests, time
B = "http://localhost:4200"
requests.post(f"{B}/api/upload", files={"file": open("book.txt", "rb")})
requests.post(f"{B}/api/generate_script", json={})
while requests.get(f"{B}/api/status/script").json().get("running"):
    print(requests.get(f"{B}/api/status/eta").json().get("eta_seconds")); time.sleep(30)
requests.post(f"{B}/api/generate_personas", json={"new_only": True})
requests.post(f"{B}/api/generate_batch")
```

```javascript
const B = "http://localhost:4200";
await fetch(`${B}/api/generate_script`, {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"});
const eta = await (await fetch(`${B}/api/status/eta`)).json();
```

`generate_script` always works on the active book: the last one uploaded, or one chosen with
`POST /api/uploads/select`; it takes no file name.

Find request fields in the Pydantic models. `GenerateScriptRequest` lives in
`app/routers/ruijerd_script_generation.py`, `GeneratePersonasRequest` in
`app/rudeus_voice_schemas.py`, and `LibrarySaveRequest` in `app/routers/voice_library.py`.
See `GET /openapi.json` for the schema or `/docs` for interactive examples.

<!-- api-reference-start -->
### Routes

366 API operations across 29 router modules. Generated from `app/api_contract/routes.json` and the route docstrings in `app/routers/` by `app/update_readme_api_reference.py`; regenerate after changing a route. Framework routes (`/openapi.json`, `/docs`, `/redoc`) and static mounts are in the contract but are not application endpoints.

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
| `POST` | `/api/generate_script/batch/start` | Process multiple text/EPUB files through three_pass_generate.py - the |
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
| `POST` | `/api/voice_library/save` | Save selected current-book characters into a cast (NARRATOR -> shared by default). |
| `POST` | `/api/voice_library/match` | Fuzzy-match the current book's characters against a cast (+shared pool). |
| `POST` | `/api/voice_library/match_bulk` | Fuzzy-match the union of characters across several saved books against a |
| `POST` | `/api/voice_library/apply` | Apply confirmed cast members onto the current voice_config by the given mapping. |
| `POST` | `/api/voice_library/apply_bulk` | Apply confirmed cast members onto several saved books' voice_config.json |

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

</details>

## Project structure

<details>
<summary>Expand the repository map (for contributors and developers)</summary>

The [module map](codebase-analysis-docs/CODEBASE_KNOWLEDGE.md#split-modules) pairs each
entry point with its implementation files. An asterisk groups files with the same
prefix.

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
├── ab_test_runtime/experiments/     # every artifact cited in GOALS/RECIPES (indexed)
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

</details>

## Contributing

- **Run `./ready.sh` before committing.** It regenerates the derived files (API contract
  snapshots, the unit-test inventory, the results index, audits) and then runs the
  release verifier. CI runs the same checks.
- Dropdown layering tests require an installed Chrome, Edge, or Chromium. Set
  `AA2_TEST_BROWSER` to its executable if automatic detection fails. A missing
  browser fails explicitly; it is not counted as skipped coverage.
- **Derived files are never merged by hand.** `.gitattributes` marks them `merge=ours`,
  and the `post-merge` hook rebuilds them. `./ready.sh` installs the hooks in a fresh
  checkout.
- **Numbers and claims are kept apart.** A number in GOALS or RECIPES names the artifact
  it came from; what the number means is a separate sentence. Read rules 19–26 in
  `CLAUDE.md` before editing either file.
- Pull requests go to `main` of `on22s/alexandria-audiobook2`.
- AI agents can send pull requests too. Follow the [directions for AI agents](.github/CONTRIBUTING.md#directions-for-ai-agents).

## Acknowledgements

- [Finrandojin](https://github.com/Finrandojin/alexandria-audiobook): the original
  Alexandria, which this fork builds on and still shares most of its code with.
- [Ayush Naphade](https://github.com/aayushnaphade): persona generation, speaker alias
  resolution and contextual review upstream, and the interface fixes reviewed from their
  fork.
- The [buddies](https://github.com/buddies/alexandria-audiobook) fork (Xiao Zhang): the
  per-line instruction lexicon ported into `instruct_lexicon.py` (MIT; notice in
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- The [Darkkingwill](https://github.com/Darkkingwill/alexandria-audiobook) fork: the
  cancellable-merge and Result-tab fixes, rebuilt in #534.
- The [cjdell](https://github.com/cjdell/alexandria-audiobook) fork: the AMD APU fp32
  fix, ported in #573.
- The [XinchaoGou](https://github.com/XinchaoGou/alexandria-audiobook) fork: the OpenAI
  reasoning-model request format and `env:NAME` API keys, ported in #574, and the idea of
  an external TTS server pool (#532).
- [Pixel Grove](https://github.com/goemon-labs/pixel-grove) by goemon-labs: the pixel art
  pictures on the page (CC0 1.0). We made the sprite sheets from that art.
- **Models:** Qwen3-TTS, Qwen3 and Muse-Glimmer.
- **Annotated text** every attribution number rests on: the Project Dialogism Novel Corpus
  (Vishnubhotla, Hammond, Hirst), RiQuA (Papay & Padó) and DraCor. The PDNC annotations
  carry no stated licence, and permission has been requested.
- **Human readings** the voice ceilings come from: Kokoro, LJSpeech, Hi-Fi TTS and
  AISHELL-3.

Every licence, and what was taken under it, is listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

MIT (see [LICENSE](LICENSE)). The attribution adapters on Hugging Face are Apache-2.0;
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the rights of the data they were
trained on.

### Third-party licenses

- [Qwen3-TTS](https://github.com/Qwen/Qwen3-TTS): Apache License 2.0, Alibaba Qwen Team
- [Qwen3](https://huggingface.co/Qwen) and [Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B): Apache License 2.0
- [llama.cpp](https://github.com/ggml-org/llama.cpp), [whisper.cpp](https://github.com/ggml-org/whisper.cpp): MIT
- [selectolax](https://github.com/rushter/selectolax) (MIT) with bundled [Lexbor](https://github.com/lexbor/lexbor) (Apache License 2.0)
