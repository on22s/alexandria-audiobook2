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

Alexandria Audiobook2 turns a text file, Markdown file, EPUB or supported DOCX
into an audiobook. A language model identifies who speaks each line and suggests
how to read it. You choose voices for the narrator and characters, listen to
the result, and redo individual lines before you export an MP3 or a chaptered M4B.

[Install Alexandria](#installation) · [Make your first audiobook](#your-first-audiobook) · [Find a guide](#guides-and-reference) · [Watch the demo](https://github.com/user-attachments/assets/6869e3bf-a9fb-49a4-a1ff-18cfd069c492)

| Choose a voice for each character | Listen and correct individual lines |
|---|---|
| ![Voices tab with separate presets for the narrator and two characters](docs/screenshots/voices.png) | ![Editor with speaker, text, delivery and playback controls for each line](docs/screenshots/editor.png) |

## Requirements

- **Language model.** Use a local server or a hosted service with an
  OpenAI-compatible API. Alexandria does not include the model weights.
  A hosted service receives your text and may charge for requests.
- **Speech.** For local Qwen3-TTS, plan on at least 8 GB of video memory
  (VRAM). We recommend 16 GB. A language model on the same card needs
  extra space. You can also use an external speech server.
- **Memory and storage.** We recommend 16 GB of RAM and about 20 GB of
  disk space for the app and speech models. Allow extra space for your
  language model, books and audio.
- **Python.** We support Python 3.12 and newer. Pinokio installs Python
  for you. Older installations can still start on 3.10 and 3.11 through
  February 28, 2027.

### GPU compatibility

| System | Local speech |
|---|---|
| NVIDIA on Windows or Linux | CUDA |
| AMD on Linux | ROCm. Integrated graphics use slower full precision. |
| AMD on Windows or Intel Mac | CPU only |
| Apple Silicon | CPU by default. Try the experimental Apple MLX option for GPU speech. |

<a name="recommended-llm-models"></a>

Use the [model guide](docs/wiki/Which-Model-For-Your-Card.md) to choose
a language model that fits your card. If you have no suitable GPU, try
[Google Colab](#google-colab).

## Installation

### Pinokio

1. Install [Pinokio](https://pinokio.computer/).
2. Click **Download** and paste `https://github.com/on22s/alexandria-audiobook2`.
3. Click **Install**. Pinokio creates `app/env`, installs PyTorch for your
   hardware and sets up the speech tools.
4. Click **Start**, then **Open Web UI**. Pinokio picks a free port.
5. Continue to [First launch](#first-launch-what-to-expect).

<details>
<summary>Updating an existing Pinokio installation</summary>

- **Update** builds and tests a new environment before switching to it.
  Your books, voices and settings stay in place. Pinokio normally installs
  Python 3.14, or 3.12 on an Intel Mac.
- Downloads take up to 5 GB (8 GB on Linux with AMD graphics). If `preparer_env`
  exists, add its size to the size of `app/env`. You also need 20% more
  free space than that total.
- If the check fails, the installer can keep the old environment.
  See [update and rollback steps](docs/wiki/Troubleshooting.md#pinokio-updates)
  before you switch back to an older release.

</details>

### Google Colab

Open the [notebook in Colab](https://colab.research.google.com/github/on22s/alexandria-audiobook2/blob/main/alexandria_colab.ipynb).
Choose a T4 GPU if available. You'll need an [ngrok account](https://dashboard.ngrok.com/signup)
for the public tunnel. The notebook starts the app without a password, and
its start check fails if you set one. Keep the tunnel address private.
Save your work before the session ends.

The [Colab guide](docs/guides/COLAB.md) explains how to run the cells,
find the logs and free GPU memory after using Ollama.

### Docker with NVIDIA

Install [Docker](https://docs.docker.com/get-docker/) and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

```bash
git clone https://github.com/on22s/alexandria-audiobook2.git
cd alexandria-audiobook2
```

For a GTX 900 or GTX 10, put `ALEXANDRIA_PYTORCH=2.14.1-cuda12.6` in
`.env` beside `docker-compose.yml` before you build. Use the default
image for an RTX 50.

```bash
docker compose up --build
```

Open `http://localhost:4200`. Compose publishes the port on `127.0.0.1`
only. The server listens on `0.0.0.0` inside the container for port forwarding.
Docker keeps the model cache in a volume and your work under `./data/`.
See [Docker file ownership](docs/guides/PROJECT_STRUCTURE.md#docker-storage).

### Authentication (optional)

Alexandria starts without a password. Anyone with the public
[Colab tunnel address](#google-colab) can use that session.

If you host the app yourself, set `ALEXANDRIA_AUTH_PASSWORD` in the server
environment before you publish a port beyond localhost or open a tunnel.
HTTP Basic authentication uses `alexandria` as the username unless you set
`ALEXANDRIA_AUTH_USERNAME`.

<a name="requests-from-other-sites"></a>

See [authentication examples](docs/wiki/API-Reference.md#authentication)
and [allowed hosts and origins](docs/wiki/API-Reference.md#requests-from-other-sites)
if you use a reverse proxy or call the app from another site.

<a name="with-your-own-environment"></a>

### Windows without Pinokio: move to Python 3.14

These steps apply if you made your own environment with `python -m venv`.
A release after February 28, 2027 may require Python 3.12 or newer.
Running `git pull` does not upgrade Python.

<details>
<summary>Move an existing NVIDIA installation, undo the move or update packages</summary>

1. Install [Python 3.14](https://www.python.org/downloads/windows/).
   Avoid 3.14.1 because torchvision does not support it.
2. Stop Alexandria. Open Command Prompt in the `app` folder.
   Keep the old environment until you have tested the new one.
3. For a GTX 900 through an RTX 40, use `cu126` below. For an RTX 50,
   replace `cu126` with `cu130` before you run the commands.

   ```bat
   ren env .env-previous
   py -3.14 -m venv env
   env\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
   env\Scripts\python -m pip install -r requirements.txt
   env\Scripts\python -m pip install --no-deps qwen-tts==0.1.1
   env\Scripts\python ..\tools\prepare_librosa_cache.py
   ```

4. Check that this command prints your GPU name and `8.0`.

   ```bat
   env\Scripts\python -c "import torch; print(torch.cuda.get_device_name(0), torch.ones(8, device='cuda').sum().item())"
   ```

5. Run `env\Scripts\python app.py`. Keep `.env-previous` if you want to
   undo the move later.

To undo the move, stop the app. Check that `.env-previous` contains
your old environment before you remove the new one. Run these commands
in `app`.

```bat
rmdir /s /q env
ren .env-previous env
```

After a later `git pull`, stop the app and update packages in `app`.
Install the requirements first. The `--no-deps` flag keeps `qwen-tts`
from installing Gradio and an older Pillow. You can ignore the warning
that `qwen-tts` requires Gradio.

```bat
env\Scripts\python -m pip uninstall -y gradio orjson
env\Scripts\python -m pip install -r requirements.txt
env\Scripts\python -m pip install --no-deps qwen-tts==0.1.1
```

On Linux or macOS, use the same package order in a new environment.
Check [the PyTorch versions for your system](python_environment.js).

</details>

## First launch: what to expect

### Connect a language model

Start your server and load a model. In **Setup**, choose **LLM Location**,
then enter the **Base URL**, **API Key** and **Model Name**. Refresh the
model list to see which names the server accepts.

| Server | Base URL for a local installation | Model name |
|---|---|---|
| [LM Studio](https://lmstudio.ai/) | `http://localhost:1234/v1` | The model you loaded |
| [Ollama](https://ollama.ai/) | `http://localhost:11434/v1` | The name in `ollama list` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `http://127.0.0.1:8090/v1` | The alias or file name in the example below |

For example, start `llama-server` with your model's file path and one slot.
Enter `local` as the key for this example.

```bash
llama-server -m Qwen3-14B-Q4_K_M.gguf --host 127.0.0.1 --port 8090 \
  -ngl 99 -c 8192 --parallel 1 --flash-attn on \
  --reasoning on --reasoning-format deepseek --reasoning-budget 1024
```

If Alexandria runs in Docker, `localhost` points inside the container.
Use a server address the container can reach.

For a hosted service, select **Remote** and enter the provider's URL and
key. You can use `env:DEEPSEEK_API_KEY` to read a key from the environment.
Under **Provider request options**, set **Runs on this machine's GPU?**
to **No** only if the model runs elsewhere.

For a reasoning model, start with **Reasoning effort** set to **low**.
Click **Test Connection**. Check the reply before you continue.
If a request is too long, [check the context size](docs/wiki/Setup-and-Serving.md#choosing-a-context-size).

### Set up speech

Open **Speech engine**. Start with **Local Model (built in)** and
**Auto (best available)**. Select **TTS Language** for your book.
Click **Auto-Configure**, then **Save Configuration**.

Allow about 4.5 GB per speech model. Pinokio downloads the models during
installation on Apple Silicon. On other systems, follow the first download
in the Editor log when you use a new model. **Compile Codec** can
add 30 to 60 seconds to the first batch. If the language model uses
the same card, finish script generation before you render audio.
Unload the language model if you need the memory.

## Your first audiobook

Save [The Lantern](docs/examples/first-book.txt) as a text file.
The sample has two characters, Mira and Theo, plus a narrator.

1. **Prepare the script.** In **Script**, upload the sample.
   Click **Test this book with the LLM**, then **Generate Annotated Script**.
   Wait for the app to split the text, identify speakers and add delivery notes.
2. **Choose voices.** In **Voices**, pick a different **Custom voice** preset
   for each speaker. Preview each voice and mark the card **Ready**.
3. **Listen and edit.** In **Editor**, click **Render Pending**, then
   **Play Sequence**. Check that Mira asks about the light and Theo answers.
   If a line sounds wrong, edit its speaker, text or delivery and regenerate it.
4. **Export the book.** Open **Batch & Tools** and select **Merge to MP3**.
   Review any differences from the source. In **Result**, download the MP3
   and listen for missing lines or changes of voice.

## Troubleshooting

If **Open Web UI** never appears, open **Terminal** beside the Pinokio
start entry. Read the first error in `logs/api/start.js/latest`.
Find related runs in `logs/sessions/` or use **Get Help** on Pinokio's
**Logs** page. Restart the existing entry after you fix the error.

For a failed task, check `logs/api/<task>-latest.log`. Hover over the
navbar build label for the running version and package details.
[Report a problem](https://github.com/on22s/alexandria-audiobook2/issues/new/choose)
with your system, GPU, steps and error. Remove private text, keys and
file paths before you share any log.

## Guides and reference

| Task | Where to look |
|---|---|
| <a name="web-interface"></a>Find a control | [Web interface](docs/guides/WEB_INTERFACE.md) · [All guides](docs/README.md) |
| Import or review a book | [Script format](docs/wiki/Script-Generation.md#script-format) · [Prompt customization](docs/wiki/Script-Generation.md#prompts) |
| Reuse or train a voice | [Voice types](docs/wiki/Voice-Types.md) · [Voice references](docs/guides/VOICE_REFERENCE.md) · [Training](docs/wiki/Training-Guide.md) |
| Export chapters, M4B or Audacity tracks | [Editor and export](docs/wiki/Editor-&-Export.md) · [Take history](docs/guides/TAKE_HISTORY.md) |
| <a name="output-files"></a>Locate saved work | [Output files](docs/guides/PROJECT_STRUCTURE.md#output-files) · [Book recovery](docs/guides/BOOK_SWITCH_RECOVERY.md) |
| Fix a failed run | [Troubleshooting](docs/wiki/Troubleshooting.md) · [Support report](docs/support-report.md) |
| <a name="api-reference"></a><a name="routes"></a>Automate a task | [API reference](docs/wiki/API-Reference.md) · [All routes](docs/wiki/API-Reference.md#routes) |
| Compare models | [Recommended models](docs/wiki/Which-Model-For-Your-Card.md#the-recommendations) · [Benchmarks and results](docs/wiki/Results.md) · [Batch performance](docs/wiki/Batch-Generation.md#tuning) |
| Test a prompt or an adapter | [Prompt comparisons](docs/wiki/Prompts-and-Adapters.md) · [Adapter setup](docs/guides/ATTRIBUTION_ADAPTER_SETUP.md) |
| <a name="contributing"></a><a name="project-structure"></a>Contribute | [Contributing](.github/CONTRIBUTING.md) · [Project structure](docs/guides/PROJECT_STRUCTURE.md) · [Research goals](GOALS.md) |
| <a name="license"></a>Check reuse rights | [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Acknowledgements](#acknowledgements) |

## Acknowledgements

Alexandria Audiobook2 is a research fork of
[Finrandojin's Alexandria](https://github.com/Finrandojin/alexandria-audiobook).
[Ayush Naphade](https://github.com/aayushnaphade) contributed persona generation,
speaker aliases, contextual review and interface fixes upstream.

- [Xiao Zhang](https://github.com/buddies/alexandria-audiobook) contributed the instruction lexicon.
- [Darkkingwill](https://github.com/Darkkingwill/alexandria-audiobook) contributed merge cancellation and Result fixes.
- [cjdell](https://github.com/cjdell/alexandria-audiobook) contributed the AMD integrated graphics fix.
- [XinchaoGou](https://github.com/XinchaoGou/alexandria-audiobook) contributed reasoning request formats, environment keys and the server pool idea.
- [Pixel Grove](https://github.com/goemon-labs/pixel-grove) by goemon-labs supplied the art for the sprite sheets under CC0 1.0.

The [attribution adapters](HF_MODEL_GUIDE.md) use Apache-2.0.
See the [research credits](docs/guides/PROJECT_STRUCTURE.md#models-and-data)
for model licenses, annotated texts and recordings.
