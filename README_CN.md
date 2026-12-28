<p align="center">
  <img src="icon.png" alt="Alexandria 2 logo" width="200">
</p>

# Alexandria Audiobook2

[![Tests](https://github.com/on22s/alexandria-audiobook2/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/on22s/alexandria-audiobook2/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/github/license/on22s/alexandria-audiobook2?style=flat-square)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue?style=flat-square&logo=python&logoColor=white)](#系统要求)
[![Hugging Face Adapters](https://img.shields.io/badge/Hugging%20Face-Adapters-yellow?style=flat-square&logo=huggingface)](https://huggingface.co/Om22s/alexandria-qwen3-attribution)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/on22s/alexandria-audiobook2/blob/main/alexandria_colab.ipynb)

[English](README.md) | 中文 | [日本語](README_JA.md) | [Español](README_ES.md) · [**试听示例音频 (MP3)**](https://github.com/user-attachments/files/25276110/sample.mp3)

Alexandria Audiobook2 把一本书变成多角色配音的有声书。你只需提供 `.txt`、`.md`、`.epub` 或受支持的 `.docx` 文件（批量模式支持 `.txt`、`.md` 和 `.epub`）；大语言模型会判断每句话的说话人和语气；文本转语音模型负责朗读；最终导出 MP3 或带章节的 M4B。

- 三遍 LLM 脚本标注与复核，支持检查点、暂停与继续。
- 本地 Qwen3-TTS 支持 CustomVoice、Clone、Voice Design 和 LoRA 音色，也可接入外部 Gradio 服务池运行 CustomVoice 与 Clone。
- 内置 Voice Lab 工具，覆盖对齐、数据集构建、LoRA 训练、画像、命名与盲测评估。
- 支持导出合并 MP3、分章音频、带章节 M4B、Audacity 工程包以及 EPUB 跟读版。
- 提供中、英、日、西四语 README 与界面本地化，支持 10 种 TTS 语言。

https://github.com/user-attachments/assets/6869e3bf-a9fb-49a4-a1ff-18cfd069c492

| 脚本生成 | 角色音色与系列演员表 |
| :---: | :---: |
| <img width="100%" src="docs/screenshots/script.png" alt="Script 标签页：原文预览、别名合并与复核选项"> | <img width="100%" src="docs/screenshots/voices.png" alt="Voices 标签页：为每个说话人选择音色与角色风格"> |

[Alexandria](https://github.com/Finrandojin/alexandria-audiobook) 的研究分支：把一本书变成多角色配音的有声书，并且**对每一个选择都做测量**——哪个模型、哪种提示词能在标注好的金标数据上正确判断“这句话是谁说的”，合成的声音离真人朗读有多近，日语的音高重音在合成后是否还在。胜出的设置就是默认值——`michel2_full` 归属提示词在 2026-09-19 最后一个基座确认后成为产品默认，其他变体仍可在 Setup 页选择。数字、失败和配方都在仓库里，而不是在博客里。

**[GOALS.md](GOALS.md)** — 每个目标的定义和当前测量值 · **[RECIPES.md](RECIPES.md)** — 产生过有效结果的训练/推理设置，以及每一个“看起来像但其实失败”的对照 · **[RESULTS_INDEX.md](RESULTS_INDEX.md)** — 全部实验产物索引 · **[Hugging Face 上的适配器](https://huggingface.co/Om22s/alexandria-qwen3-attribution)** · **[HF_MODEL_GUIDE.md](HF_MODEL_GUIDE.md)** — 适配器的发布规范

## 从这里开始

- **使用应用**：[系统要求](#系统要求) → [安装](#安装) → [首次启动](#首次启动必读) → [第一本有声书](#新手指南你的第一本有声书)。不需要先读研究结果。
- **研究与开发**：[结果速览](#结果速览)、[RECIPES.md](RECIPES.md)、[实验索引](RESULTS_INDEX.md)和[贡献](#贡献)。
- **更多帮助**：[常见问题](#常见问题)、[文档地图（英文）](docs/README.md)和[项目 Wiki（英文）](https://github.com/on22s/alexandria-audiobook2/wiki)。

## 系统要求

- [Pinokio](https://pinokio.computer/)（或下面的 Docker / Colab）
- 一个应用能通过 OpenAI 兼容 API 访问的 **LLM 服务器**——测过什么见[推荐的 LLM 模型](#推荐的-llm-模型)：
  - [llama.cpp](https://github.com/ggml-org/llama.cpp) 的 `llama-server`——上面所有数字都用它产生；支持 `--lora` 加载归属适配器，`--reasoning-budget` 限制推理预算
  - [LM Studio](https://lmstudio.ai/) 或 [Ollama](https://ollama.ai/)
  - 托管 API（测过 DeepSeek v4-pro；任何 OpenAI 风格接口都可以）
- **GPU**（用于 TTS）：最低 8 GB 显存，推荐 16 GB。每个 Qwen3-TTS 模型以 `bfloat16` 加载后约占 4.2–4.3 GB 显存（在 NVIDIA L4 上实测：PyTorch 已分配 4.18 GB、已预留 4.31 GB、`nvidia-smi` 增加 4,277 MiB；`#1133` 测得权重本身为 4.17–4.20 GB），其余显存决定批大小。LLM 需要自己的显存——16 GB 的卡可以*要么*跑一个 9–13 GB 的 GGUF，*要么*渲染音频；应用的 GPU 锁会防止两者相撞，除非你告诉它 LLM 在别处。
- **内存**：推荐 16 GB。**磁盘**：环境和 TTS 权重约 20 GB，另加你的 LLM 文件和音频。

### GPU 兼容性

| GPU | 系统 | TTS | 说明 |
|-----|-----|--------|-------|
| **NVIDIA** | Windows / Linux | 完整支持 | 通过 `torch.js` 安装 CUDA 版；Preparer 用的 whisper.cpp 以 CUDA 编译 |
| **AMD 独显** | Linux | 完整支持 | ROCm；每天在 RX 9070 XT（RDNA4，ROCm 7.2）上测。安装时按你的 `gfx` 目标用 HIP 编译 llama-cpp-python 和 whisper.cpp |
| **AMD APU / 核显** | Linux | 完整支持，较慢 | TTS 以 fp32 加载（660M/680M/780M 这一类的 bf16 有问题）；其余相同 |
| **AMD** | Windows | 仅 CPU | Windows 没有 ROCm；要用 GPU 请用 Linux |
| **Apple Silicon** | macOS | CPU 或实验性 MLX | 本地 `auto` 设备使用 CPU；可在 `config.json` 中手动选择 MPS，但在 M4 上更慢、更不准（#1650）。TTS 模式中还提供 **Apple MLX（实验性，Apple Silicon）**（支持自定义、克隆、设计和 LoRA 声音；角色合声需要本地模式）；whisper.cpp 以 Metal 编译 |
| **Intel** | macOS | 仅 CPU | |

我们在配备 AMD 显卡的 Linux 上开发和测试本应用，也会修复配备 NVIDIA 显卡的 Windows 上的问题。其他系统需要有相应设备的用户协助，因为我们无力为每种系统都购置一台电脑。如果应用在你的电脑上无法正常运行，请[提交 issue](https://github.com/on22s/alexandria-audiobook2/issues/new/choose)，并写明操作系统、显卡、操作步骤和完整的错误信息。提交前，请先删除其中的个人信息、书籍原文和文件路径。[状态页面](https://github.com/on22s/alexandria-audiobook2/issues/3775)（英文）说明了如何协助我们调试。

> **文档：**本项目的文档说明了[声音类型](docs/wiki/Voice-Types-CN.md)、[LoRA 训练](docs/wiki/Training-Guide-CN.md)和[批量生成](docs/wiki/Batch-Generation-CN.md)；本分支与上游不同之处以本 README 和 `RECIPES.md` 为准。

## 安装

### 方式 A：Pinokio（推荐）

1. 安装 [Pinokio](https://pinokio.computer/)
2. 在 Pinokio 里点 **Download**，粘贴 `https://github.com/on22s/alexandria-audiobook2`
3. 点 **Install**——创建 `app/env`，安装与平台匹配的 torch（`torch.js`），并把它钉住，防止后续安装换成 CPU 版；为你的 GPU 编译 llama-cpp-python 和 whisper.cpp
4. 点 **Start**，然后 **Open Web UI**

用 Pinokio 安装的应用使用 Python 3.14（Intel 芯片的 Mac 使用 3.12）。Python 3.10 和 3.11 已不再测试，也不再受支持。应用仍能用它们启动，并会显示提示。你目前安装的版本今后仍能启动。只有2027年2月28日之后发布的版本才可能需要 Python 3.12 或更高版本。如果你的安装用的是更旧的 Python，下一次 **Update** 会把它换成新的：

- 安装器在旧环境旁边创建新环境，检查通过后再交换两者。检查会启动应用，并在你的 GPU 上做一次计算。如果更新中断或检查失败，应用继续使用旧环境。照常启动应用，或再点一次 **Update**。
- 使用 AMD 显卡的 Linux 还有第二个环境 `preparer_env`，供 Preparer 使用。更新会在更换应用之后，用同样的方式更换它。如果这一步失败，应用仍能正常使用，Preparer 继续使用旧环境。旧环境保留在 `.preparer_env-previous`，直到下一次更新。安装旧版本的应用之前，请把这个环境也换回旧环境：删除 `preparer_env`，再把 `.preparer_env-previous` 改名为 `preparer_env`。
- 这次更新最多下载 5 GB；在使用 AMD 显卡的 Linux 上最多下载 8 GB。所需的可用磁盘空间比 `app/env` 和 `preparer_env` 占用的总和多 20%。空间不够时，更新会保留当前的 Python，并告诉你需要多少空间。
- 你的书、声音和设置不在这个环境里，不受影响。
- 旧环境保留在 `app/.env-previous`，直到下一次更新。要换回旧环境，先停止应用，删除 `app/env`，再把 `app/.env-previous` 改名为 `app/env`。安装旧版本的应用之前，请先换回旧环境，因为旧版本无法在 Python 3.14 上安装。之后的 **Update** 会再次换成新的 Python。要继续使用旧 Python 30 天，请先创建一个名为 `app/.env-wait` 的空文件。
- 如果旧环境能使用 GPU 或 `llama_cpp`，而新环境不能，应用会保留旧环境。之后的更新会等 30 天再重试。如果旧环境使用 Python 3.10 或 3.11，同一次更新会先用 Python 3.12 和旧版 PyTorch 再试一次，这可能需要重新下载 PyTorch。
- 你自己装在 `app/env` 里的软件包不会出现在新环境里。更新后请重新安装。
- 新的 Python 在应用的 `.python` 文件夹里。不要删除这个文件夹。

如果全新安装时检查失败，安装器会用 Python 3.12 和旧版 PyTorch 再试一次。在 Intel 芯片的 Mac 上，第二次使用的版本与第一次相同。

如果你在 Windows 上没有用 Pinokio 安装，请看[换到 Python 3.14 的命令](README.md#windows-without-pinokio-move-to-python-314)（英文）。`git pull` 之后，应用仍能用 Python 3.10 和 3.11 启动，但这两个版本已不再测试，也不再受支持。2027年2月28日之后发布的版本可能需要 Python 3.12 或更高版本。

以后每次 `git pull` 之后，请停止应用，再运行[同一节末尾的更新命令](README.md#windows-without-pinokio-move-to-python-314)（英文）。

### 方式 B：Google Colab（无需安装）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/on22s/alexandria-audiobook2/blob/main/alexandria_colab.ipynb)

在免费 T4 上运行。需要一个免费的 [ngrok](https://dashboard.ngrok.com/signup) 账号做隧道；笔记本里有完整步骤。

### 方式 C：Docker（NVIDIA）

```bash
git clone https://github.com/on22s/alexandria-audiobook2.git
cd alexandria-audiobook2
docker compose up --build
```

需要 [Docker](https://docs.docker.com/get-docker/) 和 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)。界面在 `http://localhost:4200`；TTS 权重首次使用时下载到卷里；上传、声音配置、适配器和音频通过绑定挂载持久化。

如果使用 GTX 900 或 GTX 10 显卡，请在构建前于 `docker-compose.yml` 旁边新建名为 `.env` 的文件，写入 `ALEXANDRIA_PYTORCH=2.14.1-cuda12.6`。RTX 50 请不要这样设置：该镜像不支持 RTX 50。

容器启动时会以 root 身份将 `./data/` 下挂载的目录和模型缓存的所有者改为 `alexandria`。随后，应用以 `alexandria` 用户的身份运行，UID 和 GID 均为 1000。如果目录很大，升级后首次启动可能需要更长时间。在 Linux 上，如果你在宿主机上的 UID 不是 1000，修改这些文件时可能需要使用 `sudo`。

> Compose 默认只发布在 `127.0.0.1`。容器内部绑定 `0.0.0.0`（Docker 转发需要）。如果你把宿主机端口发布到 `0.0.0.0`，请同时设置 `ALEXANDRIA_AUTH_PASSWORD`——见英文页的 [Authentication](README.md#authentication-optional)。如果通过域名访问（例如 `audiobooks.example.com`），还需设置 `ALEXANDRIA_ALLOWED_HOSTS`，否则请求会被拒绝（防 DNS 重绑定）——见英文页的 [Requests from other sites](README.md#requests-from-other-sites)。

## 首次启动——必读

### 1. 先启动 LLM 服务器

Alexandria 不包含 LLM。生成脚本前，下面之一必须在运行并能从 Setup 页的 Base URL 访问：

- **llama.cpp**（推荐，也是所有数字的测量环境）：
  ```bash
  llama-server -m Qwen3-14B-Q4_K_M.gguf --host 127.0.0.1 --port 8090 \
    -ngl 99 -c 8192 --parallel 1 --flash-attn on \
    --reasoning on --reasoning-format deepseek --reasoning-budget 1024
  ```
  Base URL 填 `http://127.0.0.1:8090/v1`，密钥 `local`，模型名填 `--alias`（或文件名）。
- **LM Studio**：加载模型、启动服务器，`http://localhost:1234/v1`。**优化 LM Studio 设置**按模型和显存选择加载设置；本地回退值是 8,192 token、1 个并行槽位，并非统一设置成 32k。
- **Ollama**：`http://localhost:11434/v1`，模型名按 `ollama list` 显示的填。
- **托管 API**：把**LLM 位置**切到**远程（Thunder / 网络）**，填 URL 和密钥（或 `env:DEEPSEEK_API_KEY` 从环境变量读取），并将**在此机器的 GPU 上运行？**设为**否**，这样它标注时本机可以同时渲染音频。

思考型模型没问题——反而更好。把**推理强度**设为 *low*，让服务器限制预算；不要把 `<think>` 加进禁用 token。用 **1. 设置**里的**测试连接**确认连接并查看模型回复。

上面的命令用于小规模初试，请把模型路径换成实际下载的文件。8k 不是通用保证：完整提示词、输出和推理都占用上下文。更大的批量、角色表、审阅窗口或自定义提示词可能需要更多空间；见[上下文设置说明（英文）](docs/wiki/Setup-and-Serving.md#choosing-a-context-size)。首次运行可不加载归属适配器；以后使用时必须匹配训练提示词。

### 2. 首次 TTS 生成会下载约 4.5 GB

Qwen3-TTS 权重（每个变体磁盘约 4.5 GB，以 `bfloat16` 加载到显存约 4.2–4.3 GB：CustomVoice、用于克隆和 LoRA 的 Base，以及 VoiceDesign）在第一次渲染时下载。看 Editor 的日志；卡在 0% 的下载是网络问题，不是死机。

### 3. 首批生成有预热

模型加载，若开启**编译编解码器**，还有 30–60 秒的 `torch.compile`。Editor 的活动行会告诉你是哪一个。

### 4. 显存决定你能同时做什么

TTS 加载后约占 4.2–4.3 GB 显存（`bfloat16`）加批处理余量；同一张卡上的 LLM 需要自己的空间。脚本生成占着卡时，GPU 锁会拒绝启动音频渲染，*除非*当前 LLM 配置档标记为不在本机 GPU（托管 API 或另一台机器）——那样标注和渲染可以重叠。

### 5. 出问题时去哪里看

- Script 页 Generate 按钮下方的**活动行**：运行在等什么、第几次尝试、剩余时间估计。
- `logs/api/<task>-latest.log`——每个后台任务的完整日志。
- `logs/llm_responses.log` 和 `logs/review_responses.log`——脚本生成和审阅的每一次 LLM 回复，含结束原因、token 数和耗时。旁边的 `*.requests.log` 记录了产生每条回复的完整请求，用 `request=` 编号对应，可以原样重放出错的回复。
- 运行中的任务：`GET /api/status/eta` 和 `GET /api/status/<task>`。
- **报告**页：带产物的运行历史、审阅检查点。

提交错误报告时，打开 **1. 设置** → **语音引擎** → **TTS 计时、已加载模型和支持报告**，点击**下载故障日志**（也可以访问 `GET /api/logs/diagnostics?download=true`）。它包含最近的有界故障记录以及一份轮转后的上一份日志（`logs/api/diagnostics-latest.log` 和 `.previous`），但不包含全部历史故障。记录里包含任务和阶段、异常类型、堆栈位置、可用的状态码或退出码以及哈希后的资源标识，省略了异常正文、源码行、请求体、凭据、书籍原文和完整用户路径。空日志表示没有保留下记录，不代表应用无错；磁盘已满或只读会阻止写入（请检查服务端控制台警告）。

如有需要，请一并附上现有的**支持报告**（提供运行环境、系统和 GPU 信息），并写明你的 AA2 版本或提交号、操作步骤和发生时间。分享前请检查所有附件：旧的任务日志和 LLM 请求/回复日志可能包含私密原文或服务商信息。下载文件只保存在本地，应用不会自动提交错误报告或上传这些文件。

## 新手指南：你的第一本有声书

### 开始之前
- 先用几段 `.txt`、`.md` 或 `.epub` 文本。[原创双角色示例](docs/examples/first-book-zh.txt)可保存为 `.txt` 后上传。
- 一个运行中的 LLM 服务器（见上一节）。16 GB 显卡上一个 9 GB 的 Qwen3-14B GGUF 就能得到不错的脚本；[推荐的 LLM 模型](#推荐的-llm-模型)一节的表说明每种规模能换来什么。
- 首次下载模型和预热需要时间。耗时取决于文本、模型、硬件和设置；Script 页在获得运行速度后估算剩余时间。

截图来自现有界面，不同版本的标签可能略有变化。第一次成功的标准是：下载 MP3，试听并检查是否漏行、角色是否正确。

### 第 1 步——Setup

设置侧边栏在设置搜索框上方有一个**界面语言**选择器。整个界面已翻译为简体中文（`zh-CN`）、日语（`ja`）和拉丁美洲西班牙语（`es-419`）；英语仍是默认语言，也是原文语言。所有语言目录都还是机器草稿，因此在母语审阅者批准该语言之前，选择器会把它标为“(draft)”；已翻译的安全提示会在译文下方保留英文原文。**每种语言下，任务日志和子进程输出都保持英文**：它们是调试记录，必须保持可用 grep 检索（`logs/api/*.log`）。可选的 **Pseudo-English** 模式会展开每条消息以测试版式，它不是一种翻译。该偏好只保存在浏览器中，在存储可用时于同源标签页之间同步，并且绝不会改变书籍、TTS 或转写语言、配置值或提交的技术标识符。不受支持的语言（包括 RTL 语言代码）会回退到英文，并且不改变版式方向。

![Setup：连接语言模型并设置 TTS](docs/screenshots/setup.png)

1. 选择**LLM 位置**（本地或远程），填写**基础 URL**、**API 密钥**、**模型名称**；刷新按钮可列出模型。
2. 思考型模型将**推理强度**设为 *low*，点击**测试连接**。
3. 打开**语音引擎**，TTS 模式保持**本地模型（内置）**，设备保持**自动（最佳可用）**；点击**自动配置**可填写适合显卡的批处理设置。
4. 归属提示词默认已是 `michel2_full`；模型间的例外见研究结果。要查看或修改提示词，请在设置侧边栏打开**专家设置**并进入**提示词工作室**。点击**预览更改**可先检查改动，再点击**保存配置**。在 Qwen3-14B（不加适配器）上，只询问对话行的 `michel2_spoken` 准确率更高，第 2 步也快约 3 倍（[详情（英文）](docs/features/spoken-only-attribution.md)）。把鼠标悬停在设置或它的标签上（或用键盘聚焦）半秒，就能看到它的作用，以及有测量依据时的推荐值和理由；按 Esc 关闭提示。

### 第 2 步——脚本

![Script：上传文本并生成标注脚本](docs/screenshots/script.png)

1. 上传短文本，或选择以前的上传。第一人称小说需填写叙述角色的准确名字。
2. 先点击**用 LLM 测试这本书**检查样本；通过并不保证后面每个请求都成功。再点击**生成标注脚本**。活动行依次显示切分、说话人归属、演绎指令，以及重试和预计剩余时间。
3. 完成后检查文本和角色。可选**审阅脚本（可选）**、**上下文审阅（前后各 N 条）**、**查找昵称**和**编辑别名**；用**保存当前脚本**保存。
4. 需要中断时可用**暂停**、**保存快照**、**重新开始**或**继续失败的运行**；Windows 上暂停按钮是灰的，不能用。

### 第 3 步——声音

![Voices：为每个说话人分配声音](docs/screenshots/voices.png)

1. 为每张角色卡（包括旁白）选择 **CustomVoice** 预设并试听。首次运行不必准备克隆录音或训练适配器。
2. 跑通后再尝试**自定义声音**（最快）、**内置 LoRA 声音**、**克隆声音**、**LoRA 声音**、**声音设计**、**角色合声**，或点击**生成人物设定**（由模型描述每个角色、生成参考音频并分配为克隆声音）。
3. 可选**建议 LoRA 声音**、风格时间线和系列声音阵容；**保存到声音阵容** / **应用声音阵容**可复用角色声音。

### 第 4 步——编辑器

![Editor：试听、修改并渲染分块](docs/screenshots/editor.png)

1. 点击**渲染待处理项**；首次运行可能需要下载 TTS 权重并预热。
2. 试听，修改文本、说话人或演绎指令，重新生成有问题的分块。
3. 在**录音审阅队列**中点击**检查声音**运行漂移检查，再勾选**表中仅显示漂移**检查偏离角色声音的分块。
4. 打开**批处理与工具**，点击**合并为 MP3**。

### 第 5 步——结果

1. 播放并下载 MP3，或点击**下载全部（zip）**打包下载 MP3 和 M4B，检查短文本是否完整、声音是否符合预期。
2. 跑通后再上传整本书。可选**逐章导出**（**导出章节**）、**导出到 Audacity** 或带元数据和章节标记的**导出 M4B**。

### 出问题了
活动行会说明运行在等什么。查看 `logs/api/<task>-latest.log`，然后看[常见问题](#常见问题)。

## 结果速览

下面的每个数字都在固定的测试集上、带成对对照测得，并注明测试集。它们是基准测试结果，不是对你那本书的保证。

### 谁在说话——说话人归属准确率

“四本书产品测试集”是四部日译轻小说中 768 条带说话人标注的对话行，通过应用自身的三遍流水线在 temperature 0、JSON schema 下打分。提示词的形态是本项目发现的最大单一杠杆；`michel2_full` 变体（在每个请求周围附上 2,000 字符的上下文，方法沿用 Michel 等人）在所有测过的基座模型上都胜出。以下为基座模型、无适配器、reasoning low（RECIPES §"Prompt variants × bases"，2026-09-18）：

| 基座模型 | 文件 | 默认提示词 | `michel2_full` | 说明 |
|---|---:|---:|---:|---|
| DeepSeek v4-pro（API，关闭思考） | — | 91.1 | **94.9** | 思考 low、8k：**95.4**——云端上限，跑一遍测试集约 $0.50–0.75 |
| Qwen3.8-27B UD-Q4_K_M | 16.5 GB | 82.9 | 89.8 | `michel2` **90.9**——本地最好成绩 |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 22.4 GB | — | **89.6** | IQ3_XXS（13.2 GB）/ IQ2_XXS（10.8 GB）在九部 PDNC 小说上为 91.6 / 90.5 |
| Muse-Glimmer-30B UD-Q3_K_XL | 13.4 GB | 81.5 | **90.5** | 产品自带的基座；`michel2` 86.6；关闭推理 72.1 |
| Qwen3-14B Q4_K_M | 9.0 GB | 66.1 | **82.0** | 仅靠提示词 +16，所有基座里增益最大 |
| Qwen3.5-9B / Qwen3-8B Q4_K_M | 5–6 GB | 62.6 / 60.8 | **74.9 / 77.0** | #616 之后的提示词；两者在最难的那本书上都崩了 |

**本地 vs 云端**（目标 4.2，每本书最好的本地成绩对 DeepSeek 最好成绩）：97.3% / 97.5% / 94.5% / 92.9%。两本书落在目标要求的 5% 区间之外。在全部 28 部 PDNC 小说上，最好的本地模型 Qwen3.8-27B UD-Q3_K_XL 有 **20 部**在 5% 以内；没达标的几部正在按每本 40 个窗口重新测量。

- **适合你显卡的模型**：九部 PDNC 小说（2,655 行、`michel2_full`、reasoning low）的按显存梯度推荐见[适合你显卡的模型](docs/wiki/Which-Model-For-Your-Card-CN.md)：16–32 GB 用 Qwen3.8-27B UD-Q3_K_XL（12.5 GB，95.2%，建议加载适配器），12 GB 用 Qwen3.8-27B Q2_K_XL（9.4 GB，93.7%，该量化下加载适配器无提升），8 GB 用 Qwen3.8-27B UD-IQ2_XXS（6.9 GB，88.7%，建议加载适配器），6 GB 用 Qwen3-8B Q4_K_M（4.7 GB，77.0%（四册测试），建议加载适配器）。

### 适配器——只用版权干净的数据训练

用于说话人归属任务的 LoRA 适配器，训练数据只有 20 部公有领域 PDNC 小说、RiQuA 和 CC0 剧本改写的散文（没有任何轻小说文本，没有任何不能再分发的东西）。已公开在 Hub：[Om22s/alexandria-qwen3-attribution](https://huggingface.co/Om22s/alexandria-qwen3-attribution)。

| 适配器 | 测试集 | 基座 | 适配器 | 变化 |
|---|---|---:|---:|---:|
| Qwen3-14B rights-clean，seed 1 | 四本书，reasoning low，budget 1024 | 66.1 | 74.7 | **+8.6** |
| 同配方，seed 2 | 同上 | 66.1 | 74.9 | **+8.8** |
| seed 1 / seed 2 | 《爱玛》，未参与训练（318 行） | 68.9 | 75.8 / 69.5 | +6.9 / +0.6 |
| Qwen3.8-27B `michel2` 适配器 | 四本书，Q4_K_M，关闭推理 | 87.4 | 88.3 | +0.9（第一档；更低量化排队中） |
| Qwen3.6-35B-A3B `michel2` 适配器 | 量化阶梯 IQ1_M → Q4_K_XL | — | — | 排队中 |

四本书上的增益在两个随机种子间复现；未训练书目上的增益还没有（两个种子在《爱玛》上不一致）。适配器原本是为了提升基座模型——结果大部分提升来自提示词——所以它们现在的任务是**量化能做到多小**：对每个基座，找到 base + 适配器在 `michel2_full` 下仍留在 4.2 区间内的最小档位。模型卡上也如实写着：《太阳照常升起》是 20 部训练小说之一，所以 PDNC 结果只在真正未训练的八部上汇总。

### 声音——对照真人上限

| 目标 | 度量 | 结果 |
|---|---|---|
| 2.1 说话人相似度 | ECAPA 余弦相似度，生成音频 vs 真人朗读，以同一朗读者自身一致性为 100% | 英语 clone 93%（LJSpeech）/ 86%（第二位朗读者）；日语 98%；中文待 2.2 锚点修复后重测。目标 95%。 |
| 2.8 一本书里声音不变 | CustomVoice 旁白 120 行的半音漂移，对照开头几行的锚点 | 按原 instruct **3.49 半音**；加每角色身份锚点 **2.53 半音**（ECAPA 0.737 → 0.771）。整本书的运行排队中。 |
| 2.9 音高承载的意义 | 日语重音核后 H→L 下降的实现率，音拍经 CTC 对齐 | 真人朗读 72.6%，clone 74.4%，LoRA 71.2%——合成达到了接近真人的水平 |
| 空白音 | LoRA 声音每行开头的静音 | 中位 310–340 ms，占全书 4–5%；拼接时裁掉（−45 dBFS，保留 40/80 ms） |
| 第一遍对话检测 | 引号切分器在全部 28 部 PDNC 小说上 | 片段召回 99.84%，精确率 94.89%——带引号的英文切分不需要调用模型 |

已达成并有测试守住的目标（GOALS 第二部分）：选择缺口已闭合、每个生成文件都是真实音频、一个角色一个声音、输出可复现、快于实时、不可读内容不会进入 TTS、外来词按外来词朗读，以及测量完整性规则 6.1–6.4。

## 工作原理

<img src="docs/architecture.png" alt="Alexandria Audiobook2 架构图" width="100%" />

顶部一行是一本书经过的顺序：上传并修复来源 → 预检与规范化 → **第一遍：切分** → **第二遍：归属说话人** → **第三遍：添加演绎指令** → 质量门与恢复 → 审阅与身份稳定 → 分配角色与候选声音 → 批量 TTS 与校验 → 编辑、合并、导出。下方的方框是执行每一步的代码；可编辑的源文件是 [`docs/architecture.drawio.svg`](docs/architecture.drawio.svg)。

## 本分支相对上游的改动

按你会遇到的顺序：

- **三遍脚本生成**——切分、归属、指令——每一遍的请求文本量、每请求行数、周围上下文都在 Setup 页可调，按遍检查点，可续跑、可暂停。
- **可选择的归属提示词变体**（`default`、`michel`、`michel2`、`michel2_full`、`michel2_shot`、`michel2_spoken`），每一个都在同一金标上测过；你看到、编辑、保存为预设的就是实际发送的提示词文本。
- **推理模型是一等公民**：推理强度设置到达每一次 LLM 调用，请求带 JSON schema，服务器不报告推理 token 时从 trace 里估算，重试上限跟随配置的 token 预算。不再需要把 `<think>` 加进禁用 token。
- **LLM 配置档**：本地和远程两套，各有 URL、密钥（或 `env:NAME`）、模型、超时、重试/退避策略、自定义请求头和请求体；一套放弃时切换到另一套；“LLM 是否在本机 GPU 上”的开关，让托管模型标注时本机可以同时渲染音频；**手动传输**模式——你就是模型：应用把每个请求写进文件，等你粘贴回复。
- **第一遍对话检测**：自动 / 仅引号 / 仅模型。
- **Script 页的进度显示**：活动行显示运行正在等什么，重试按尝试次数显示，剩余时间由流水线自己估算；**重新开始**、**保存快照**，以及一个在 Windows 上会置灰而不是每次点击都报错的**暂停**按钮。
- **3. 声音**：只为*还没有声音的角色*生成人设或推荐 LoRA 声音，并先把现有声音存进库；每角色**身份锚点**，演绎指令改不了音色，并支持**变化点**（“从这一行起这个角色变老了”）；系列声音阵容与声音库；昵称发现；克隆参考导入需登记权利（文字稿、来源、权利依据）。
- **4. 编辑器**：渲染音频偏离说话人声音的片段会被标记；拼接时裁掉空白音。
- **导出**：128 kbps MP3、带文件名模板的分章导出、Audacity 工程包、带章节的 M4B。
- **Voice Lab**：一本有声书进去，一个命名好的 LoRA 声音出来——Preparer（对齐 + 可选 LLM 富化）→ 去重 → 批量 LoRA 训练 → 画像 → 命名，每个阶段都在应用自己的环境里运行。
- **报告页**：运行历史、审阅检查点、基准测试（环境 · LLM · TTS · 训练）。
- **归属适配器**通过 `llama-server --lora` 提供，只用版权干净的数据训练，在 Hub 上发布，模型卡写明测了什么、没测什么。
- **测量纪律**：`GOALS.md`、`RECIPES.md`、只重建不合并的结果索引、每个产物带来源信息、发布校验器，以及由 `ready.sh` 刷新的、已提交到仓库的[单元测试清单](app/tests/unit_test_inventory.json)。

## 截图

| | |
|---|---|
| <img width="100%" src="docs/screenshots/setup.png" alt="Setup"> | <img width="100%" src="docs/screenshots/script.png" alt="Script"> |
| <img width="100%" src="docs/screenshots/voices.png" alt="Voices"> | <img width="100%" src="docs/screenshots/editor.png" alt="Editor"> |

## 主要功能

### 脚本智能
- **任何 OpenAI 兼容的 LLM**——llama.cpp（所有数字都用它测得）、LM Studio、Ollama、DeepSeek/OpenAI 风格 API；两套保存的配置档可互相切换。
- **三遍标注**——第一遍把文本切成旁白和对话行（引号切分器或模型），第二遍根据已建立的角色表和周围上下文给每行分配说话人，第三遍为每行写演绎指令。每一遍有自己的温度和请求大小。
- **测过的提示词变体**——在 Setup 页选择归属提示词；下拉项名称与 RECIPES 一致，文本可编辑。
- **审阅遍**——第二次 LLM 处理，把对话里的归属标签移到单独的 NARRATOR 行（不丢失文字）、拆分错归的旁白、合并过度切分的旁白、校验 instruct 字段；带 ±N 上下文的审阅；跨系列批量审阅，可先发现昵称，可正反两遍；可选的**仅标注审阅**（`prompts.review_labels_only: true` 或 `review_script.py --labels-only`）只返回说话人和演绎指令、绝不改写原文，不会因标点改动丢失说话人修正，但不能拆分或合并行（[详情（英文）](docs/features/labels-only-review.md)）。
- **来源导入与核对**——单本上传支持受控的 **DOCX 预览**（需确认精确文本预览，单独保留原文件与衍生文本，见 [DOCX 导入范围（英文）](docs/docx-preview-design.md)）、可选的 **Calibre OPDS 目录**浏览与导入（凭据保存在本地操作系统凭据存储中，见 [Calibre OPDS 导入（英文）](docs/calibre-opds.md)）、可选的 **EPUB 导入快照**（见 [EPUB 提取报告指南（英文）](docs/epub-extraction-report.md)），以及无需调用模型的**说话人标签审阅**（见 [说话人标签审阅（英文）](docs/speaker-label-review.md)）。
- **身份稳定**——合并重复角色名、记住角色被叫过的每一个别名、第一人称叙述者处理、译者前言剥离、乱码来源修复。
- **恢复**——按遍检查点、断电后续跑、API 重试耗尽时暂停而不是让分块失败、已完成前缀快照、不动设置的重新开始。

### 语音生成
- **内置 Qwen3-TTS**——无需外部服务器；也支持外部 Gradio 服务器池。
- **六种声音类型**——**自定义声音**（9 个预设，支持 instruct 控制）、**内置 LoRA 声音**（随附的训练适配器）、**克隆声音**（3–30 秒参考音频，建议 7–15 秒以保持稳定，导入时登记权利）、**LoRA 声音**（你训练的适配器）、**声音设计**（文字描述）、**角色合声**（多人同说）。
- **身份锚点 + 风格时间线**——每角色一段 instruct 改不掉的固定描述，并可在某一行起改变角色的声音风格。
- **人设生成**——LLM 描述每个角色，Voice Design 渲染参考音频，自动分配克隆声音；默认只处理新增角色。
- **批量渲染**——按长度分桶的子批次、显存感知调度、可选 `torch.compile` 编解码器，中端显卡 3–6 倍实时。
- **漂移检查**——渲染出的片段与说话人参考比对，偏离的会被标记。
- **十种语言**——英、中、法、德、意、日、韩、葡、俄、西，或自动检测。

### 编辑与导出
- **分块编辑器**，支持单块重新生成、仅看被标记的、顺序播放。
- 说话人之间与同一说话人内部的**自然停顿**；拼接时**裁掉空白音**。
- **合并 MP3（128 kbps）**、逐行音频、带文件名模板的**分章导出**、**Audacity** 多轨工程包、带章节的 **M4B**。

### Voice Lab 与工具
- **准备器**——有声书 + EPUB/TXT → 对齐好的（音频，文本）样本对，可选 LLM 富化（说话人、叙述风格、情绪基调）。
- **数据集**与 **LoRA 训练**页处理单个声音；整库的批量训练、去重、画像、命名。
- 适配器**盲评**——对比、晋升、带回执回滚。
- **报告**——运行历史、审阅检查点、基准测试清单。

## 界面说明

各页的每一个控件在英文页的 [Web interface](README.md#web-interface) 一节逐项列出；这里只概括：

- **整个界面**——包含**工作区**、五个带编号的步骤页（1–5）和**高级**工具（设计器、试音、准备器、数据集、训练、语音实验室、报告），顶部栏的主题按钮可在 8 套主题间切换（浅色、夜间、极夜、赛博朋克、面包、韭葱、PC-98 浅色、PC-98 深色）。
- **1 · 设置**——默认显示**连接**和**语音引擎**；在侧边栏开启**专家设置**后会显示**限制与重试**、**音频与时间**、**生成**、**脚本策略**（含**仅含括号的段落**）和**提示词工作室**。可用**查找设置**搜索，用**预览更改**检查未保存改动，底部有**启用任务通知**。TTS 模式支持**本地模型（内置）**、**外部服务器**和 **Apple MLX（实验性，Apple Silicon）**；设备可选**自动（最佳可用）**、**CUDA GPU 0 号**、**CUDA GPU 1 号**或 **CPU**（`mps` 可在 `config.json` 中设置）。
- **2 · 脚本**——上传或复用（含 **DOCX 预览**、可选 **Calibre OPDS** 目录导入和 **EPUB 导入快照**）、第一人称叙述者、批处理模式与排序（仅支持 `.txt`、`.md` 和 `.epub`，不接受 `.docx`）、**生成标注脚本** / **重新开始** / **暂停** / **保存快照** / **取消** / **继续失败的运行**、合并重复角色名、剥离译者前言、审阅与上下文审阅、昵称与别名、批量审阅、已保存脚本、**说话人标签审阅**、手动传输面板。
- **3 · 声音**——每说话人一张卡片与**别名**下拉、隐藏就绪、人设生成范围、先存库、LoRA 推荐、候选应用/忽略、暂停人设运行的校验并保存/续跑、风格时间线、系列声音阵容；在**高级：旁白、角色设定、推荐及全书声音**中可**整本书使用一个声音**；克隆导入对话框支持**清理增益（1.0 = 不变）**、**移除直流偏移**、**准备清理后的候选**，试听后点击**接受清理后的候选**。
- **4 · 编辑器**——顶部工具栏包含**渲染待处理项**、**播放序列**、**批处理与工具**（**全部重新生成**、**合并为 MP3**）、**编辑器工具**和**编辑器键盘快捷键**（`空格` 播放、`↑↓` 导航、`R` 重新渲染、`E` 编辑文本）；**录音审阅队列**汇总发现与缺失证据（含**检查声音**、**表中仅显示漂移**、**审阅保留的录音**与**检查并恢复**，见 [take-review-queue.md](docs/take-review-queue.md)）；单行检查支持**已保存行的准备预览（不是历史证明）**与**语音输入和已保存证据**（见 [recorded-speech-input.md](docs/recorded-speech-input.md)），行停顿控件提供可选的**推荐间隔**；**编辑器工具**含**发音**（以及针对当前书的**本书中写作 1/2/1900 的日期**和**发现英语同形异义词**）、**按章节生成**和**按章节和说话人修复音频**。
- **5 · 结果**——播放、下载 MP3 与**下载全部（zip）**、**发送到 Audiobookshelf（手动）**（可保存服务器 URL 和操作系统凭据存储中的 API 密钥）、Audacity 导出、M4B 导出（含**来源元数据和封面建议**、标题、作者、旁白、年份、描述、封面图片、按分块章节）、**逐章导出**（**导出章节**，含文件名模板、编号补位、格式、书名、系列名、卷、章节（可选）、按分块、仅已更改、要求就绪、预览名称、预设）。
- **设计器 / 试音 / 准备器 / 数据集 / 训练 / 语音实验室 / 报告**——报告页支持用**解释此报告**让已配置的 LLM 用通俗语言解释所选报告；其余见英文页对应小节，以及 [PREPARER_GUIDE_CN.md](docs/guides/PREPARER_GUIDE_CN.md)、[lora_CN.md](docs/guides/lora_CN.md)、[BATCH_PROCESSOR_GUIDE_CN.md](docs/guides/BATCH_PROCESSOR_GUIDE_CN.md)。

## 性能

在 RX 9070 XT（16 GB，ROCm）上、GPU 锁下一次一个任务测得（除非另注）：

| 任务 | 速度 |
|---|---|
| 批量 TTS 渲染，CustomVoice | 3–6 倍实时 |
| LoRA 声音重训，一个适配器（200 段） | 约 5.4 分钟 |
| 身份门检查，一个适配器 | 2.0–2.7 分钟 |
| 三遍归属，一部小说 40 个窗口，本地 A3B IQ2/IQ3 GGUF，reasoning low | 每部约 30–50 分钟 |
| Qwen3-14B Q4_K_M 在 llama.cpp 里完全放进显卡 | 约 32 tok/s |
| 全部单元测试（CPU，23,000 多项测试） | CI 分 6 个分片运行 |

**批处理设置**：在显存允许的范围内尽量调高并行工作进程，开启子批处理，长书开启编译编解码器（预热 30–60 秒后解码快 3–4 倍）。在 RX 9070 XT（16 GB，ROCm，未编译编解码器）上用 `app/tts_vram_benchmark.py`（40–500 字符混合长度文本块）测得：`bfloat16` 加载后模型本身约占 4.2–4.3 GB，4、8、16 行批次的 `torch.cuda.max_memory_allocated()` 峰值约为 **7.3、9.6、11.8 GB**，**自动配置**据此设定参数。较短样本的峰值更低（例如英文 `README.md` 中 48 行 CustomVoice 吞吐测试在 4、8、16 个工作进程下为 5.9、5.7、6.8 GB，NVIDIA L4 上 4 行批次为 5.08 GB）；PyTorch 预留显存和驱动报告的总用量（`nvidia-smi` / `rocm-smi`）会更高。详见[批量生成](docs/wiki/Batch-Generation-CN.md)。

**ROCm 说明**：应用自己套用 RDNA 专用设置（`device_utils.enable_rocm_optimizations`）；AMD APU 上 TTS 用 fp32；LLM 侧 RDNA4 上 ROCm 比 Vulkan 快约 11%，KV 缓存量化是让 27B 和 TTS 同时挤进 16 GB 的关键。千万不要用 PyPI 的 `llama-cpp-python` 轮子覆盖安装器编译的 HIP 版——那是纯 CPU 版，而且会静默替换。

## 脚本格式

标注脚本是一个 JSON 数组；每个条目是 TTS 要读的一行：

```json
[
  {"speaker": "NARRATOR", "text": "雨已经下了三天。", "instruct": "低沉、平稳、不急不缓。"},
  {"speaker": "MARA", "text": "我们该回头了。", "instruct": "紧张、轻声、近乎耳语。"},
  {"speaker": "TOMAS", "text": "还不行。", "instruct": "平直、坚决。"}
]
```

- `speaker` 是 `NARRATOR` 或角色表里的大写角色名（模型判断不了时是 `UNKNOWN`；审阅遍和别名会清理这些）。
- `text` 就是说出口的话——归属标签（“她说”）属于旁白而非对话，引号会去掉：说话这个事实由 speaker 字段承载，不靠标点。
- `instruct` 是第三遍写的演绎指令；Voices 页的身份锚点在渲染时叠加，所以 instruct 改不了声音是谁。

### 非语言声音
第三遍把发声写成可读的文字（“Ahh!”、“Mmm…”、“Haha!”）并配上 instruct；TTS 直接读出来。任何不可读的内容（裸标签、图形假名）都不会到达引擎——目标 5.1。

### 中文书籍处理提示
- **TTS 语言**设为 `Chinese`（或 `Auto`）。
- 中文归属的探针见 `app/experiments/chinese_attribution.py`（WP / JY 语料，角色匿名化）：Qwen3-14B 基座在 150 行上 146/150，rights-clean 适配器不增不减；n=1000 的单元已排队。
- 来源修复会处理常见的编码乱码；上传后仍显示乱码的书，在**编辑器**里改正对应的行。

## 输出文件

英文页 [Output files](README.md#output-files) 有完整列表。要点：`uploads/` 是你上传的书；`annotated_script.json` / `voice_config.json` 是当前书及其声音；`scripts/` 是脚本库；`voicelines/` 每块一个音频；`cloned_audiobook.mp3` 是合并结果；`audiobook.m4b`、`chapter_exports/` 是导出；`logs/api/` 与 `logs/review_responses.log` 是日志；`ab_test_runtime/experiments/` 是全部测量产物。

## API 参考

完整的 HTTP 路由表由 `app/update_readme_api_reference.py` 根据 `app/api_contract/routes.json` 自动生成，位于英文页的 [Routes](README.md#routes)；认证说明与核心流程示例见英文页 [API reference](README.md#api-reference) 和[中文 API 参考](docs/wiki/API-Reference-CN.md)。运行中的应用在 `/docs` 提供交互式文档，`/openapi.json` 提供 OpenAPI schema。`GET /api/book/recovery` 只读地报告待处理的书切换、已移开的证据和可用的恢复命令。

## 推荐的 LLM 模型

每一行都在四本书产品测试集（768 行）上、用应用自身的流水线在 temperature 0、JSON schema、reasoning low（1,024 token 预算）下测得（RECIPES §"Prompt variants × bases"，2026-09-18）。“最佳变体”是在 Setup 里应选的归属提示词。

| 模型 | GGUF | 适合的显卡（文件 + 上下文） | 最佳变体 | 分数 | 适合什么 |
|---|---|---:|---|---:|---|
| DeepSeek v4-pro（托管 API） | — | 无需 | `michel2_full`，思考 low 8k | **95.4** | 上限；一本测试集大小的书约 $0.50–0.75 |
| Qwen3.8-27B UD-Q4_K_M | 16.5 GB | 24 GB | `michel2` | **90.9** | 本地最佳；带示例的 `michel2_shot` 在最难的书上最高（94.4） |
| Qwen3.6-35B-A3B UD-Q4_K_XL / IQ3_XXS / IQ2_XXS | 22.4 / 13.2 / 10.8 GB | 24 / 16 / 16 GB | `michel2_full` | 四本书 89.6；九本书 IQ3 / IQ2 为 91.6 / 90.5 | 用 `--n-cpu-moe` 卸载部分专家后能塞进 16 GB 显卡的 MoE，IQ2 也只比 Q4 差一分；量化阶梯正测到 IQ1_M |
| Muse-Glimmer-30B UD-Q3_K_XL | 13.4 GB | 16 GB | `michel2_full` | **90.5** | 强，但必须开推理并用 deepseek 推理格式，绝不能 `--skip-chat-parsing` |
| Qwen3-14B Q4_K_M | 9.0 GB | 12 GB | `michel2_full` | 82.0 | 提示词带来 +16；rights-clean 适配器在 `default` 提示词下再 +8.6 |
| Qwen3.5-9B / Qwen3-8B Q4_K_M | 5–6 GB | 8 GB | `michel2_full` | 约 72 | 8 GB 显卡的选择；两者在最难的书上都崩（47 / 62） |

在所有基座上都成立的规律：
- `michel2_full` ≥ `michel2` ≥ `michel` ≥ `default`（唯一例外是 Qwen3.8，`michel2` 比 `michel2_full` 高一分）。周围文本块是最大的一步。
- 带示例（`michel2_shot`）除了 Qwen3.8 之外从不加分。
- **在 `default` 提示词上训练的适配器换提示词就会掉分。** rights-clean Qwen3-14B 适配器用 `default`；`michel2` 适配器用 `michel2_full`。
- 会推理的模型开 reasoning low 并在服务器端限预算，都比关掉好；预算 512 / 1024 / 2048 是平的（适配器单元 +8.1 / +8.6 / +8.8）。不要禁用 `<think>`。
- 空闲 GPU 上 temperature 0 是确定的：重跑得到逐行相同的分数。你看到的“噪声”都是另一个任务在共用显卡。

## 常见问题

### Pinokio 报告 Whisper 安装不完整

打开 **Repair bundled Whisper installation**，如果重试失败请查看安装日志。如果出错后 Pinokio 仍显示安装器正在运行，请先停止该安装器再重试。在校验好固定版本的源码与模型、且编译出的 `whisper-cli` 通过启动检查之前，启动器会持续标记安装不完整；现有的应用环境和书籍数据都会保留。如果日志报告模型校验和不匹配，或者 `whisper.cpp` 源码目录被改动或未固定到指定版本，请先保留这些文件并将受影响的模型或源码目录移到一旁再重试，安装器不会静默覆盖它们。菜单里的轻量级文件检查本身不会校验旧安装的校验和。

### Pinokio 到不了 “Open Web UI”

`start.js` 等待 Alexandria 打印服务地址。导入失败、端口占用、Python 回溯和 FastAPI 启动失败都会让启动器明确停下，而不是停在 **Starting**。

1. 打开正在运行或失败的 Start 条目旁的 **Terminal**，读第一个回溯或启动错误。导航栏的构建标签显示实际运行的版本；悬停可看 Python 与包版本。
2. 打开 Pinokio 的 **Logs** 页，选最近的 Alexandria 会话。其 **Get Help** 报告会打包相关启动器日志和系统信息（经 Pinokio 常规的密钥/路径脱敏）便于分享。
3. 直接看文件：当前启动器日志是 `logs/api/start.js/latest`，带时间戳的运行在旁边，`logs/sessions/` 把相关的 install/start/helper 运行归组。应用任务日志（脚本生成、审阅、音频）仍在 `logs/api/*-latest.log`。
4. 修好第一个启动错误后，停止并重新启动已有的 `start.js` 条目。不要为绕过端口占用再启动一份。`env_doctor.py` 会报告 `app/env` 缺失或 torch 被后续安装换成 CPU 版——这是最常见的两个原因。

启动器使用 Pinokio 分配的空闲端口并把 Alexandria 绑定到 `127.0.0.1`；不需要也不建议写死端口。

### 脚本生成时“闲置”很久
看 Generate 下方的活动行：它写着步骤、单元、第几次尝试、在等什么（模型、限流退避、重试）。如果几分钟没有变化，是 LLM 服务器不回应了——在 Setup 里测试。因**重试用尽时 → 暂停并等待我**而暂停的运行，正在等你点击**恢复**。

### 暂停按钮是灰的
Windows 上应用无法挂起工作进程；那里**暂停**直接禁用，而不是每次点击都失败。**取消**和**继续失败的运行**可用。

### 脚本生成失败
- 模型的回答不在 JSON 约定内：从上表选模型，保持 schema 开启，推理设为 low。`logs/review_responses.log` 有原始回复。
- 上下文长度：检查服务器错误和 token 数。完整提示词、角色表、上下文、输出与推理预算都必须放得下。请求过大时缩小批量/审阅窗口，或在显存允许时增加上下文；8k 并非一定有问题，32k 也并非总能安全加载。见[上下文设置说明（英文）](docs/wiki/Setup-and-Serving.md#choosing-a-context-size)。
- 完全没有 API：把**请求的发送方式**切到 `manual`，在 **2. 脚本**页面板里自己回答提示词。

### 模型下载失败或很慢
TTS 权重在第一次渲染时从 Hugging Face 下载；代理或下载了一半的缓存会表现为卡在 0%。删掉 Hugging Face 缓存里的残缺文件重试；`download_model.py` 可在应用外下载。

### TTS 生成失败
- `logs/api/audio-latest.log`——第一个 traceback 才是真正的原因。
- AMD APU：应用自动用 fp32；如果你强制了 `bf16`，去掉它。
- “不出声”的合并适配器（目标 2.3）是训练声音的缺陷，身份门会在晋升前拦下；此时给该角色先用内置预设。

### 批量生成慢
开启**编译编解码器**和**子批处理**，把**并行工作进程**设到显存允许的值；首批包含模型加载和编译预热。同一张卡上的 LLM 会把 TTS 能用的显存减半——托管 LLM 请标记为不在本机 GPU。

### 显存不足
降低**并行工作进程**和**每批最大项数**；显存余量检查会拒绝启动装不下的批次，所以运行中途 OOM 通常意味着检查之后有别的进程占了显卡。

### MP3 文件损坏或很小（428 字节）
ffmpeg 缺失或不在 PATH；安装器会把它装进环境，所以 428 字节的文件说明应用没在 `app/env` 里运行。每个生成文件都会被校验（目标 3.2）——Editor 会标记该分块。

### 音质问题
短于约 7 秒的克隆参考会得到不稳定的声音（目标 2.2 的发现）；导入门现在会规范化并测量它们。描述音色的 instruct（“低沉”“沙哑”）会和声音打架——身份锚点会剥掉这些词；审计发现 1–4% 的 instruct 带有它们。

### 文本乱码或缺字
上传时的来源修复处理常见编码；仍显示 `â€™` 的书，在**编辑器**里改正对应的行。图形假名等不可读内容会在到达 TTS 前按设计丢弃（目标 5.1）。

### 崩溃后保存的书打不开
加载或保存一本书会一次替换多个文件，应用会把这次切换记入事务日志。被中断的切换会在下次打开书时自动完成或回滚。如果文件与事务日志不一致，应用不会猜测，而是拒绝打开，并在**工作区**按顺序给出要尝试的命令。在 Alexandria 文件夹中用应用的 Python 运行：

```bash
python app/book_state_recovery.py inspect --hash
python app/book_state_recovery.py finish
python app/book_state_recovery.py quarantine --accept-current-files
```

`inspect` 只读，报告待处理的事务日志、每个文件的预期状态与当前状态、工作文件夹和崩溃残留。`finish` 立即执行应用本身使用的恢复。`quarantine --accept-current-files` 是最后手段：保留当前文件不动，把事务日志和工作文件夹移到 `.book-switch-quarantine-*`，不删除任何内容。旧版本应用写的事务日志需要 `migrate-legacy --trust-journal-hashes`。各种崩溃状态和退出码见[中文指南](docs/guides/BOOK_SWITCH_RECOVERY_CN.md)。

## 提示词自定义

三遍各读 `app/` 下的一个提示词文件：`app/default_prompts_segment.txt`、`app/default_prompts_attribute.txt`、`app/default_prompts_instruct.txt`（系统消息、`---SEPARATOR---`、带 `{roster}` 和 `{batch}` 占位符的用户消息）。审阅遍读取仓库根目录下的 `review_prompts.txt`。

- **变体**：`app/attribution_prompt_variants.py` 定义每个归属变体如何改写请求（`michel2_full` 的周围文本块、`michel2_shot` 的示例……）。Setup 的下拉选择其一；显示的文本就是将要发送的。
- **预设**：在 **1. 设置**里编辑文本并保存为预设；预设保存在 `config.json` 里，重启后仍在。**重置为默认值**不重启即可重新读取文件。
- **模型将看到的内容**显示当前设置下第二遍会发送的确切系统与用户消息（`POST /api/prompts/attribution_preview`）。
- 改提示词就改变了测量：RECIPES 里的分数属于它的变体，适配器属于训练它的提示词。

## 项目结构

`app/three_pass_generate.py` 调用 `app/sylphiette_*.py` 执行三遍脚本生成。`app/project.py` 负责音频生成和导出，`app/orsted_*.py` 负责文本分块和章节规划。前端的 `app-eris-*.js` 与 `app-kishirika-*.js` 位于 `app/static/js/`。

完整目录见英文版的[项目结构](README.md#project-structure)。[模块对照表](codebase-analysis-docs/CODEBASE_KNOWLEDGE.md#split-modules)列出了各入口对应的实现文件。

## 贡献

- 提交前运行 `./ready.sh`：它重新生成派生文件（API 契约快照、单元测试清单、结果索引、审计），然后运行发布校验器。CI 跑同样的检查。
- 派生文件从不手工合并——`.gitattributes` 把它们标为 `merge=ours`，`post-merge` 钩子重建它们。`./ready.sh` 会在新检出里安装钩子。
- GOALS 或 RECIPES 里的数字要指明产物；关于数字含义的断言是另一句话。改这两个文件前先读 `CLAUDE.md` 的规则 19–26。
- PR 提到 `on22s/alexandria-audiobook2` 的 `main`。
- AI 代理也可以提交 PR，请遵循[给 AI 代理的说明（英文）](.github/CONTRIBUTING.md#directions-for-ai-agents)。

## 致谢

- [Finrandojin](https://github.com/Finrandojin/alexandria-audiobook)——原版 Alexandria，本分支建立在其上，绝大部分代码仍与之共享。
- [Ayush Naphade](https://github.com/aayushnaphade)——上游的人设生成、说话人别名解析和上下文审阅；以及从他的分支审阅采纳的 UX 修复。
- [buddies](https://github.com/buddies/alexandria-audiobook) 的分支（Xiao Zhang）——移植进 `instruct_lexicon.py` 的逐行 instruct 词表（MIT；声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）。
- [Darkkingwill](https://github.com/Darkkingwill/alexandria-audiobook) 的分支——#534 中重做的可取消合并与 Result 页修复。
- [cjdell](https://github.com/cjdell/alexandria-audiobook) 的分支——#573 移植的 AMD APU fp32 修复。
- [XinchaoGou](https://github.com/XinchaoGou/alexandria-audiobook) 的分支——#574 移植的 OpenAI 推理模型请求格式与 `env:NAME` 密钥引用，以及外部 TTS 服务器池的思路（#532）。
- [Pixel Grove](https://github.com/goemon-labs/pixel-grove)（作者 goemon-labs）：页面上的像素画（CC0 1.0）。精灵图由我们用这些作品制作。
- Qwen3-TTS、Qwen3 和 Muse-Glimmer 提供模型；Project Dialogism Novel Corpus（Vishnubhotla、Hammond、Hirst）、RiQuA（Papay & Padó）和 DraCor 提供每个归属数字所依赖的标注文本——PDNC 的标注未声明许可证，已向作者请求授权；Kokoro、LJSpeech、Hi-Fi TTS 和 AISHELL-3 提供声音上限所用的真人朗读。

## 许可证

MIT（见 [LICENSE](LICENSE)）。Hub 上的归属适配器为 Apache-2.0；训练数据的权利见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

### 第三方许可证

- [Qwen3-TTS](https://github.com/Qwen/Qwen3-TTS)——Apache License 2.0，阿里巴巴 Qwen 团队
- [Qwen3](https://huggingface.co/Qwen) 与 [Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B)——Apache License 2.0
- [llama.cpp](https://github.com/ggml-org/llama.cpp)、[whisper.cpp](https://github.com/ggml-org/whisper.cpp)——MIT
