<p align="center">
  <img src="icon.png" alt="Alexandria 2 标志" width="200">
</p>

# Alexandria Audiobook2

[![Tests](https://github.com/on22s/alexandria-audiobook2/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/on22s/alexandria-audiobook2/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/github/license/on22s/alexandria-audiobook2?style=flat-square)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue?style=flat-square&logo=python&logoColor=white)](#系统要求)
[![Hugging Face Adapters](https://img.shields.io/badge/Hugging%20Face-Adapters-yellow?style=flat-square&logo=huggingface)](https://huggingface.co/Om22s/alexandria-qwen3-attribution)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/on22s/alexandria-audiobook2/blob/main/alexandria_colab.ipynb)

[English](README.md) | 中文 | [日本語](README_JA.md) | [Español](README_ES.md) · [**试听音频示例（MP3）**](https://github.com/user-attachments/files/25276110/sample.mp3)

Alexandria Audiobook2 能把纯文本、Markdown、EPUB 和符合要求的 DOCX 文件制作成有声书。语言模型会判断每句话是谁说的，并给出朗读建议。你可以为旁白和各个角色选择声音，逐句试听、修改和重新生成音频，最后导出 MP3 或带章节的 M4B 文件。

[安装 Alexandria](#安装) · [制作第一本有声书](#你的第一本有声书) · [查阅指南](#指南与参考资料) · [观看演示](https://github.com/user-attachments/assets/6869e3bf-a9fb-49a4-a1ff-18cfd069c492)

| 为每个角色选择声音 | 逐句试听和修改 |
|---|---|
| ![“声音”页为旁白和两名角色分别设置了预设声音](docs/screenshots/voices.png) | ![编辑器中每行都有说话人、文本、朗读指示和播放控件](docs/screenshots/editor.png) |

## 系统要求

- **语言模型**　使用兼容 OpenAI API 的本地服务器或托管服务。Alexandria 不包含语言模型权重。托管服务会收到你的文本，并可能按请求收费。
- **语音合成**　在本机运行 Qwen3-TTS 至少需要 8 GB 显存，建议使用 16 GB。如果语言模型也在同一张显卡上运行，还要为它预留显存。你也可以连接外部语音服务器。
- **内存和磁盘空间**　建议配备 16 GB 内存，并为应用和语音模型预留约 20 GB 磁盘空间。语言模型、书籍和音频还会占用额外空间。
- **Python**　应用支持 Python 3.12 及更高版本。Pinokio 会自动安装 Python。使用 Python 3.10 或 3.11 的旧安装仍可启动，过渡期至 2027年2月28日。

### GPU 兼容性

| 系统 | 本地语音合成 |
|---|---|
| Windows 或 Linux 上的 NVIDIA 显卡 | CUDA |
| Linux 上的 AMD 显卡 | ROCm。集成显卡使用单精度（fp32）计算，速度较慢。 |
| Windows 上的 AMD 显卡，或搭载 Intel 处理器的 Mac | 仅支持 CPU |
| 搭载 Apple 芯片的 Mac | 默认使用 CPU。要用 GPU 合成语音，可以试用实验性的 Apple MLX 选项。 |

<a name="推荐的-llm-模型"></a>

参照[按显存选择模型的指南](docs/wiki/Which-Model-For-Your-Card-CN.md)选择适合你显存容量的语言模型。如果没有合适的 GPU，可以试试 [Google Colab](#google-colab)。

<a name="从这里开始"></a>

## 安装

### Pinokio

1. 安装 [Pinokio](https://pinokio.computer/)。
2. 点击 **Download**，粘贴 `https://github.com/on22s/alexandria-audiobook2`。
3. 点击 **Install**。Pinokio 会创建 `app/env`，安装适合你硬件的 PyTorch 版本，并配置语音工具。
4. 点击 **Start**，再点 **Open Web UI**。Pinokio 会自动选择空闲端口。
5. 按[首次启动](#首次启动)中的步骤完成设置。

<details>
<summary>通过 Pinokio 更新已有安装</summary>

- 点击 **Update** 后，Pinokio 会先创建并测试新环境，再替换旧环境。书籍、声音和设置都会保留。Pinokio 通常安装 Python 3.14，在搭载 Intel 处理器的 Mac 上则安装 3.12。
- 下载量最多为 5 GB（Linux 上使用 AMD 显卡时为 8 GB）。如果有 `preparer_env`，请把它的大小和 `app/env` 的大小相加。还需预留比总大小多 20% 的磁盘空间。
- 如果检查未通过，安装程序可以保留旧环境。切回旧版本前，请先阅读[更新与回退步骤](docs/wiki/Troubleshooting.md#pinokio-updates)（英文）。

</details>

### Google Colab

在 Colab 中打开[笔记本](https://colab.research.google.com/github/on22s/alexandria-audiobook2/blob/main/alexandria_colab.ipynb)。如果可以选择 GPU，请选 T4。建立公网隧道需要 [ngrok 账号](https://dashboard.ngrok.com/signup)。

笔记本启动应用时不设密码。如果给应用设置密码，启动检查就会失败。请勿分享隧道地址。会话结束前记得保存工作成果。

[Colab 指南](docs/guides/COLAB_CN.md)介绍了如何运行各个代码单元、查看日志，以及用完 Ollama 后如何释放显存。

### 使用 NVIDIA 显卡运行 Docker

安装 [Docker](https://docs.docker.com/get-docker/) 和 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)。

```bash
git clone https://github.com/on22s/alexandria-audiobook2.git
cd alexandria-audiobook2
```

如果你用的是 GTX 900 或 GTX 10 系列显卡，请先在 `docker-compose.yml` 所在目录的 `.env` 文件中写入 `ALEXANDRIA_PYTORCH=2.14.1-cuda12.6`，再构建镜像。RTX 50 系列请使用默认镜像。

```bash
docker compose up --build
```

打开 `http://localhost:4200`。Compose 只在宿主机的 `127.0.0.1` 上发布端口。容器内的服务器监听 `0.0.0.0`，以便 Docker 转发连接。

Docker 把模型缓存保存在卷中，把你的工作文件保存在 `./data/` 下。详见 [Docker 文件归属和权限](docs/guides/PROJECT_STRUCTURE.md#docker-storage)（英文）。

### 身份验证（可选）

Alexandria 默认不设密码。任何知道 [Colab 公网隧道地址](#google-colab)的人都能使用该会话。

如果你自行部署服务器，请在向本机以外开放端口或建立隧道前，先设置服务器环境变量 `ALEXANDRIA_AUTH_PASSWORD`。HTTP 基本身份验证的默认用户名是 `alexandria`，可通过 `ALEXANDRIA_AUTH_USERNAME` 更改。

如果使用反向代理，或从其他网站调用应用，请参阅[身份验证示例](docs/wiki/API-Reference.md#authentication)和[允许的主机与来源](docs/wiki/API-Reference.md#requests-from-other-sites)（英文）。

### 在 Windows 上手动迁移到 Python 3.14

如果你用 `python -m venv` 自行创建了环境，没有使用 Pinokio，请按以下步骤操作。2027年2月28日之后发布的版本可能要求使用 Python 3.12 或更高版本。运行 `git pull` 不会升级 Python。另见[英文迁移说明](README.md#windows-without-pinokio-move-to-python-314)。

<details>
<summary>迁移已有的 NVIDIA 环境、撤销迁移或更新软件包</summary>

1. 安装 [Python 3.14](https://www.python.org/downloads/windows/)。请避开 3.14.1，因为 torchvision 不支持这个版本。
2. 停止 Alexandria，在 `app` 文件夹中打开命令提示符。测试完新环境之前，请保留旧环境。
3. GTX 900 到 RTX 40 系列显卡使用下面的 `cu126`。如果用的是 RTX 50 系列，请先把 `cu126` 改成 `cu130`，再执行命令。

   ```bat
   ren env .env-previous
   py -3.14 -m venv env
   env\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
   env\Scripts\python -m pip install -r requirements.txt
   env\Scripts\python -m pip install --no-deps qwen-tts==0.1.1
   env\Scripts\python ..\tools\prepare_librosa_cache.py
   ```

4. 运行下面的命令，确认输出包含你的显卡名称和 `8.0`。

   ```bat
   env\Scripts\python -c "import torch; print(torch.cuda.get_device_name(0), torch.ones(8, device='cuda').sum().item())"
   ```

5. 运行 `env\Scripts\python app.py`。保留 `.env-previous`，以便日后恢复旧环境。

如需撤销迁移，请先停止应用。删除新环境前，务必确认旧环境还在 `.env-previous` 中。然后在 `app` 目录下运行以下命令。

```bat
rmdir /s /q env
ren .env-previous env
```

以后每次执行 `git pull` 后，请先停止应用，再在 `app` 目录下[更新软件包](README.md#windows-without-pinokio-move-to-python-314)。先安装依赖项。`--no-deps` 可以防止 `qwen-tts` 安装 Gradio 和旧版 Pillow。可以忽略 `qwen-tts` 需要 Gradio 的警告。

```bat
env\Scripts\python -m pip uninstall -y gradio orjson
env\Scripts\python -m pip install -r requirements.txt
env\Scripts\python -m pip install --no-deps qwen-tts==0.1.1
```

在 Linux 或 macOS 上，请在新环境中按相同顺序安装软件包。先查看[适合你系统的 PyTorch 版本](python_environment.js)。

</details>

## 首次启动

### 连接语言模型

要使用中文界面，请打开 **Setup**，在 **Interface language** 中选择“简体中文”。

启动服务器，加载语言模型。打开“设置”，选择“LLM 位置”，填写“基础 URL”“API 密钥”和“模型名称”。刷新模型列表，查看服务器接受的名称。

| 服务器 | 本地部署的基础 URL | 模型名称 |
|---|---|---|
| [LM Studio](https://lmstudio.ai/) | `http://localhost:1234/v1` | 已加载的模型 |
| [Ollama](https://ollama.ai/) | `http://localhost:11434/v1` | `ollama list` 列出的名称 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `http://127.0.0.1:8090/v1` | 模型别名或下例中的文件名 |

下面的命令启动 `llama-server`，一次处理一个请求。请将模型文件名换成你的模型路径。本例的 API 密钥填 `local`。

```bash
llama-server -m Qwen3-14B-Q4_K_M.gguf --host 127.0.0.1 --port 8090 \
  -ngl 99 -c 8192 --parallel 1 --flash-attn on \
  --reasoning on --reasoning-format deepseek --reasoning-budget 1024
```

如果 Alexandria 在 Docker 中运行，`localhost` 指的是容器自身。请填写容器能访问的服务器地址。

使用托管服务时，选择“远程”，填写服务商的 URL 和密钥。也可以用 `env:DEEPSEEK_API_KEY` 从环境变量读取密钥。只有当模型在其他设备上运行时，才在“提供方请求选项”中把“在此机器的 GPU 上运行？”设为“否”。

如果使用推理模型，建议先把“推理强度”设为 `low`。点击“测试连接”，检查回复后再继续。如果请求过长，请[检查上下文大小](docs/wiki/Setup-and-Serving-CN.md#选择上下文大小)。

### 设置语音合成

打开“语音引擎”，先选“本地模型（内置）”和“自动（最佳可用）”。将“TTS 语言”设为书籍的语言。点击“自动配置”，再点“保存配置”。

每个语音模型约需 4.5 GB。对于搭载 Apple 芯片的 Mac，Pinokio 会在安装时下载模型。其他系统首次使用某个模型时才会下载，可以在“编辑器”的日志中查看进度。

启用“编译编解码器”后，首批音频可能要多等 30 到 60 秒。如果两个模型共用一张显卡，请先生成完整脚本，再生成音频。显存不足时，请先从显存中移除语言模型。

## 你的第一本有声书

把[《小灯》](docs/examples/first-book-zh.txt)保存为文本文件。示例中有米拉和西奥两个角色，还有一位旁白。请把“TTS 语言”设为“中文”。

1. **准备脚本**

   在“脚本”页上传示例。点击“用 LLM 测试这本书”，再点“生成标注脚本”。等待应用切分文本、识别说话人并添加朗读指示。
2. **分配声音**

   在“声音”页选择“自定义声音”，给每位说话人分配不同的预设。逐个试听，再把每张卡片标为“就绪”。
3. **试听和修改**

   在“编辑器”里点击“渲染待处理项”，再点“播放序列”。确认是米拉问灯光够不够，西奥回答。如果某句听起来不对，请修改说话人、文本或朗读指示，重新生成这一句。
4. **导出有声书**

   打开“批处理与工具”，选择“合并为 MP3”。核对脚本和原文的差异。在“结果”页下载 MP3，听听有没有漏读或角色声音混淆的地方。

## 常见问题

如果 Pinokio 没有显示 **Open Web UI**，请打开启动项旁的 **Terminal**，查看 `logs/api/start.js/latest` 中的第一条错误。可在 `logs/sessions/` 中查找相关记录，或在 Pinokio 的 **Logs** 页点击 **Get Help**。解决问题后，重新运行原来的启动项。

如果某项任务失败，请查看 `logs/api/<task>-latest.log`。把鼠标移到导航栏的版本标签上，可以查看当前版本和软件包信息。[报告问题](https://github.com/on22s/alexandria-audiobook2/issues/new/choose)时，请注明系统、显卡、操作步骤和错误信息。分享日志前，请删去涉及隐私的内容、书籍原文、密钥和文件路径。

## 指南与参考资料

| 我想做什么 | 查阅资料 |
|---|---|
| 查找界面控件 | [界面说明](docs/guides/WEB_INTERFACE.md) · [中文指南](docs/wiki/Home-CN.md) · [全部指南](docs/README.md) |
| 导入或审阅书籍 | [脚本格式](docs/wiki/Script-Generation-CN.md#脚本格式) · [自定义提示词](docs/wiki/Script-Generation-CN.md#提示词) |
| 复用或训练声音 | [声音类型](docs/wiki/Voice-Types-CN.md) · [参考录音](docs/guides/VOICE_REFERENCE_CN.md) · [训练指南](docs/wiki/Training-Guide-CN.md) |
| 导出章节、M4B 或 Audacity 音轨 | [编辑与导出](docs/wiki/Editor-&-Export-CN.md) · [历史录音](docs/guides/TAKE_HISTORY_CN.md) |
| 查找保存的文件 | [输出文件](docs/guides/PROJECT_STRUCTURE.md#output-files) · [恢复书籍](docs/guides/BOOK_SWITCH_RECOVERY_CN.md) |
| 排查错误 | [故障排查](docs/wiki/Troubleshooting-CN.md) · [支持报告](docs/support-report.md) |
| 自动执行任务 | [API 参考](docs/wiki/API-Reference-CN.md) · [全部路由](docs/wiki/API-Reference.md#routes) |
| 比较模型 | [推荐模型](docs/wiki/Which-Model-For-Your-Card-CN.md#推荐) · [测试结果](docs/wiki/Results-CN.md) · [批量生成性能](docs/wiki/Batch-Generation-CN.md#调优) |
| 测试提示词或适配器 | [提示词对比](docs/wiki/Prompts-and-Adapters-CN.md) · [安装适配器](docs/guides/ATTRIBUTION_ADAPTER_SETUP_CN.md) |
| 参与项目 | [贡献指南](.github/CONTRIBUTING.md) · [项目结构](docs/guides/PROJECT_STRUCTURE.md) · [研究目标](GOALS.md) |
| 了解使用权限 | [MIT 许可证](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md) · [致谢](#致谢) |

## 致谢

Alexandria Audiobook2 是基于 [Finrandojin 开发的 Alexandria](https://github.com/Finrandojin/alexandria-audiobook) 的研究分支。[Ayush Naphade](https://github.com/aayushnaphade) 为上游项目开发了角色设定生成、说话人别名和上下文审阅功能，并修复了界面问题。

- [Xiao Zhang](https://github.com/buddies/alexandria-audiobook) 提供了朗读指示词库。
- [Darkkingwill](https://github.com/Darkkingwill/alexandria-audiobook) 增加了取消合并的功能，并修复了“结果”页的问题。
- [cjdell](https://github.com/cjdell/alexandria-audiobook) 修复了 AMD 集成显卡的问题。
- [XinchaoGou](https://github.com/XinchaoGou/alexandria-audiobook) 提供了推理模型的请求格式、从环境变量读取密钥的方法，以及服务器池的设计思路。
- 页面上的精灵图使用了 goemon-labs 的 [Pixel Grove](https://github.com/goemon-labs/pixel-grove) 美术素材，按 CC0 1.0 授权。

[说话人识别适配器](HF_MODEL_GUIDE.md)采用 Apache-2.0 许可证。模型许可、标注语料和录音来源见[研究资料与致谢](docs/guides/PROJECT_STRUCTURE.md#models-and-data)。
