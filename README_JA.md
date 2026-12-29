<p align="center">
  <img src="icon.png" alt="Alexandria 2 のロゴ" width="200">
</p>

# Alexandria Audiobook2

[![Tests](https://github.com/on22s/alexandria-audiobook2/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/on22s/alexandria-audiobook2/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/github/license/on22s/alexandria-audiobook2?style=flat-square)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue?style=flat-square&logo=python&logoColor=white)](#動作要件)
[![Hugging Face Adapters](https://img.shields.io/badge/Hugging%20Face-Adapters-yellow?style=flat-square&logo=huggingface)](https://huggingface.co/Om22s/alexandria-qwen3-attribution)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/on22s/alexandria-audiobook2/blob/main/alexandria_colab.ipynb)

[English](README.md) | [中文](README_CN.md) | 日本語 | [Español](README_ES.md) · [**音声サンプルを聴く（MP3）**](https://github.com/user-attachments/files/25276110/sample.mp3)

Alexandria Audiobook2 は、テキスト、Markdown、EPUB、対応する形式の DOCX ファイルからオーディオブックを作るアプリです。言語モデルが各行の話者を判定し、読み方を提案します。地の文と登場人物に声を割り当て、試聴して気になる行だけを作り直せます。完成した音声は MP3 またはチャプター付きの M4B で書き出せます。

[インストール](#インストール) · [最初のオーディオブック](#最初のオーディオブック) · [ガイドを探す](#ガイドと参考資料) · [デモを見る](https://github.com/user-attachments/assets/6869e3bf-a9fb-49a4-a1ff-18cfd069c492)

| 登場人物ごとに声を選ぶ | 1 行ずつ聴いて直す |
|---|---|
| ![ナレーターと 2 人の登場人物に別々のプリセットを割り当てた「声」タブ](docs/screenshots/voices.png) | ![話者、本文、演技指示を編集し、行ごとに再生できるエディター](docs/screenshots/editor.png) |

## 動作要件

- **言語モデル**　OpenAI 互換 API を備えたローカルサーバーか外部サービスを使います。言語モデルの重みはアプリに含まれません。外部サービスを使う場合は本文が送信され、リクエストに応じて料金がかかることがあります。
- **音声合成**　手元のパソコンで Qwen3-TTS を使う場合、ビデオメモリー（VRAM）の目安は最低 8 GB、推奨 16 GB です。同じ GPU で言語モデルも動かす場合は、さらにメモリーが必要です。外部の音声合成サーバーも使えます。
- **メモリーとディスク容量**　推奨メモリーは 16 GB です。アプリと音声モデル用に約 20 GB の空き容量を確保してください。言語モデル、本、音声ファイルの保存には別途空き容量が必要です。
- **Python**　対応バージョンは 3.12 以降です。Pinokio を使うと Python も自動で入ります。既存の Python 3.10、3.11 環境でも 2027年2月28日までは起動できます。

### GPU と OS

| 環境 | ローカルでの音声合成 |
|---|---|
| NVIDIA GPU 搭載の Windows または Linux | CUDA |
| AMD GPU 搭載の Linux | ROCm。内蔵 GPU では単精度（fp32）で計算するため、処理に時間がかかります。 |
| AMD GPU 搭載の Windows または Intel Mac | CPU のみ |
| Apple シリコン搭載の Mac | 既定では CPU。GPU を使う場合は実験機能の Apple MLX を試せます。 |

<a name="推奨-llm-モデル"></a>

[GPU 別の推奨モデル](docs/wiki/Which-Model-For-Your-Card-JA.md)を参考に、ビデオメモリーに収まる言語モデルを選んでください。対応する GPU がない場合は [Google Colab](#google-colab) も使えます。

## インストール

### Pinokio

1. [Pinokio](https://pinokio.computer/) をインストールします。
2. **Download** をクリックし、`https://github.com/on22s/alexandria-audiobook2` を貼り付けます。
3. **Install** をクリックします。Pinokio が `app/env` を作成し、ハードウェアに合った PyTorch と音声処理ツールをインストールします。
4. **Start** をクリックし、**Open Web UI** を開きます。Pinokio が空きポートを自動で選びます。
5. [初回起動](#初回起動)に進みます。

<details>
<summary>Pinokio で既存の環境を更新する</summary>

- **Update** を選ぶと、Pinokio が新しい環境を作成し、動作を確かめてから切り替えます。本、声、設定はそのまま残ります。通常は Python 3.14、Intel Mac では 3.12 が入ります。
- ダウンロードの容量は最大 5 GB（AMD GPU 搭載の Linux では 8 GB）です。更新時には `app/env` と `preparer_env`（ある場合）の合計サイズより 20% 多い空き容量も確保してください。
- 動作確認に失敗した場合は、以前の環境を引き続き使えることがあります。元のバージョンに戻す前に、[更新と復元の手順](docs/wiki/Troubleshooting.md#pinokio-updates)（英語）を確認してください。

</details>

### Google Colab

[Colab でノートブックを開きます](https://colab.research.google.com/github/on22s/alexandria-audiobook2/blob/main/alexandria_colab.ipynb)。GPU を選べる場合は T4 を使います。公開トンネルの作成には [ngrok のアカウント](https://dashboard.ngrok.com/signup)が必要です。

ノートブックはパスワードなしでアプリを起動します。アプリにパスワードを設定すると、起動確認に失敗します。トンネルのアドレスは他の人に教えないでください。セッションが終わる前に作業内容を保存してください。

セルの実行方法、ログの場所、Ollama を使った後に GPU メモリーを解放する方法は [Colab ガイド](docs/guides/COLAB_JA.md)を参照してください。

### NVIDIA GPU で Docker を使う

[Docker](https://docs.docker.com/get-docker/) と [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) をインストールします。

```bash
git clone https://github.com/on22s/alexandria-audiobook2.git
cd alexandria-audiobook2
```

GTX 900 または GTX 10 シリーズを使う場合は、ビルド前に `docker-compose.yml` と同じフォルダーの `.env` に `ALEXANDRIA_PYTORCH=2.14.1-cuda12.6` と記入します。RTX 50 シリーズでは既定のイメージを使います。

```bash
docker compose up --build
```

`http://localhost:4200` を開きます。Compose がホスト側でポートを公開するのは `127.0.0.1` のみです。コンテナ内のサーバーは Docker から接続を転送できるように `0.0.0.0` で待ち受けます。

Docker はモデルのキャッシュをボリュームに、作業ファイルを `./data/` に保存します。詳しくは [Docker でのファイルの所有権](docs/guides/PROJECT_STRUCTURE.md#docker-storage)（英語）を参照してください。

### 認証と外部からのアクセス

初期設定ではパスワードを求めません。[Colab の公開トンネル](#google-colab)のアドレスを知っている人は誰でもそのセッションを使えます。

自分でサーバーを運用する場合は、外部にポートを公開したり、トンネルを開いたりする前に、サーバーの環境変数 `ALEXANDRIA_AUTH_PASSWORD` を設定してください。HTTP 基本認証のユーザー名は既定で `alexandria` です。`ALEXANDRIA_AUTH_USERNAME` で変更できます。

リバースプロキシを使う場合や、別のサイトからアプリを呼び出す場合は、[認証の設定例](docs/wiki/API-Reference.md#authentication)と[許可するホストとオリジン](docs/wiki/API-Reference.md#requests-from-other-sites)（英語）を確認してください。

### Windows で Pinokio を使わずに Python 3.14 に移行する

自分で `python -m venv` を使って環境を作成した場合の手順です。2027年2月28日より後のリリースでは、Python 3.12 以降が必要になる場合があります。`git pull` を実行しても Python は更新されません。[英語版の移行手順](README.md#windows-without-pinokio-move-to-python-314)も参照できます。

<details>
<summary>NVIDIA 環境の移行、元の環境への復元、パッケージの更新</summary>

1. [Python 3.14](https://www.python.org/downloads/windows/) をインストールします。3.14.1 は torchvision が対応していないため避けてください。
2. Alexandria を停止し、`app` フォルダーでコマンドプロンプトを開きます。新しい環境の動作確認が済むまで、以前の環境を残しておきます。
3. GTX 900 から RTX 40 シリーズまでは、次のコマンドの `cu126` を使います。RTX 50 シリーズでは実行前に `cu126` を `cu130` に書き換えてください。

   ```bat
   ren env .env-previous
   py -3.14 -m venv env
   env\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
   env\Scripts\python -m pip install -r requirements.txt
   env\Scripts\python -m pip install --no-deps qwen-tts==0.1.1
   env\Scripts\python ..\tools\prepare_librosa_cache.py
   ```

4. 次のコマンドで GPU の名前と `8.0` が表示されることを確認します。

   ```bat
   env\Scripts\python -c "import torch; print(torch.cuda.get_device_name(0), torch.ones(8, device='cuda').sum().item())"
   ```

5. `env\Scripts\python app.py` を実行します。後で元に戻せるように `.env-previous` を残しておきます。

移行を取り消すには、まずアプリを停止します。新しい環境を削除する前に、`.env-previous` に以前の環境が残っていることを確認してください。次のコマンドを `app` フォルダーで実行します。

```bat
rmdir /s /q env
ren .env-previous env
```

以後は `git pull` のたびにアプリを停止し、`app` フォルダーで[パッケージを更新](README.md#windows-without-pinokio-move-to-python-314)します。先に依存パッケージをインストールします。`--no-deps` を付けると、`qwen-tts` が Gradio と古い Pillow をインストールするのを防げます。`qwen-tts` に Gradio が必要という警告は無視できます。

```bat
env\Scripts\python -m pip uninstall -y gradio orjson
env\Scripts\python -m pip install -r requirements.txt
env\Scripts\python -m pip install --no-deps qwen-tts==0.1.1
```

Linux と macOS でも、新しい環境に同じ順序でパッケージをインストールします。[各環境に対応する PyTorch のバージョン](python_environment.js)を確認してください。

</details>

## 初回起動

### 言語モデルに接続する

日本語で操作するには、**Setup** を開き、**Interface language** で「日本語」を選びます。

サーバーを起動し、モデルを読み込みます。「セットアップ」で「LLM の場所」を選び、「ベース URL」「API キー」「モデル名」を入力します。モデル一覧を更新すると、サーバーで使える名前を確認できます。

| サーバー | ローカル環境のベース URL | モデル名 |
|---|---|---|
| [LM Studio](https://lmstudio.ai/) | `http://localhost:1234/v1` | 読み込んだモデル |
| [Ollama](https://ollama.ai/) | `http://localhost:11434/v1` | `ollama list` に表示される名前 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `http://127.0.0.1:8090/v1` | 別名または次の例のファイル名 |

次の例では、`llama-server` を 1 スロットで起動します。ファイル名を手元のモデルのパスに置き換え、API キーには `local` と入力してください。

```bash
llama-server -m Qwen3-14B-Q4_K_M.gguf --host 127.0.0.1 --port 8090 \
  -ngl 99 -c 8192 --parallel 1 --flash-attn on \
  --reasoning on --reasoning-format deepseek --reasoning-budget 1024
```

Docker で Alexandria を実行すると、`localhost` はコンテナ自身を指します。コンテナから接続できるサーバーのアドレスを指定してください。

外部サービスを使う場合は「リモート」を選び、提供元の URL とキーを入力します。`env:DEEPSEEK_API_KEY` と入力すると環境変数からキーを読み込めます。モデルを別のマシンで動かす場合に限り、「プロバイダーリクエストオプション」の「このマシンの GPU で実行しますか？」を「いいえ」にします。

推論モデルの場合は、まず「推論の強さ」を `low` にします。「接続をテスト」をクリックし、応答を確認してから進みます。リクエストが長すぎるときは[コンテキスト長](docs/wiki/Setup-and-Serving-JA.md#コンテキスト長の選び方)を確認してください。

### 音声合成を設定する

「音声エンジン」を開き、まず「ローカルモデル（組み込み）」と「自動（最適なもの）」を選びます。「TTS 言語」を本の言語に合わせ、「自動設定」をクリックしてから「設定を保存」をクリックします。

音声モデル 1 つにつき約 4.5 GB の空き容量を確保してください。Apple シリコン搭載の Mac では Pinokio がインストール時にダウンロードします。ほかの環境では、各モデルを初めて使うときに「エディター」のログでダウンロードの進み具合を確認できます。

「コーデックをコンパイル」を有効にすると、最初のバッチに 30～60 秒ほど余分にかかることがあります。言語モデルと音声モデルが同じ GPU を使う場合は、先に台本を完成させてください。メモリーが足りない場合は、音声を生成する前に言語モデルをアンロードします。

## 最初のオーディオブック

[『雨の図書館』](docs/examples/first-book-ja.txt)をテキストファイルとして保存します。登場人物はミナとソウタです。地の文にはナレーターの声を使います。「TTS 言語」は「日本語」にします。

1. **台本を作る**

   「台本」でサンプルをアップロードします。「この本を LLM でテスト」をクリックし、続いて「注釈付き台本を生成」をクリックします。本文の分割、話者の判定、演技指示の追加が終わるまで待ちます。
2. **声を選ぶ**

   「声」で話者ごとに異なる「カスタム音声」のプリセットを選びます。試聴してから、各カードの「準備完了」にチェックを入れます。
3. **聴いて直す**

   「エディター」で「保留分をレンダリング」をクリックし、「シーケンスを再生」で聴きます。傘のことを尋ねるのがソウタ、答えるのがミナになっているか確認します。気になる行は話者、本文、演技指示を修正し、その行だけ作り直します。
4. **書き出す**

   「バッチとツール」を開き、「MP3に結合」を選びます。原文との違いを確認し、「結果」で MP3 をダウンロードします。読み飛ばしや声の取り違えがないか聴いて確かめます。

## トラブルシューティング

Pinokio に **Open Web UI** が表示されない場合は、起動項目の横にある **Terminal** を開き、`logs/api/start.js/latest` の最初のエラーを確認します。関連する記録は `logs/sessions/` にあります。Pinokio の **Logs** ページで **Get Help** も使えます。原因を取り除いたら、同じ起動項目から再起動してください。

タスクが失敗した場合は `logs/api/<task>-latest.log` を確認します。ナビゲーションバーのビルド番号にポインターを合わせると、バージョンとパッケージの情報が表示されます。[不具合を報告する](https://github.com/on22s/alexandria-audiobook2/issues/new/choose)際は、OS、GPU、操作手順、エラーの内容を添えてください。ログを共有する前に、非公開の本文、キー、ファイルパスを削除してください。

## ガイドと参考資料

| 目的 | 参照先 |
|---|---|
| 操作項目を探す | [画面の使い方](docs/guides/WEB_INTERFACE.md) · [日本語 Wiki](docs/wiki/Home-JA.md) · [ガイド一覧](docs/README.md) |
| 本を取り込んで台本を確認する | [台本の形式](docs/wiki/Script-Generation-JA.md#台本の形式) · [プロンプトの変更](docs/wiki/Script-Generation-JA.md#プロンプト) |
| 声を再利用する、学習させる | [声の種類](docs/wiki/Voice-Types-JA.md) · [参照音声](docs/guides/VOICE_REFERENCE_JA.md) · [学習ガイド](docs/wiki/Training-Guide-JA.md) |
| 章、M4B、Audacity トラックを書き出す | [編集と書き出し](docs/wiki/Editor-&-Export-JA.md) · [テイク履歴](docs/guides/TAKE_HISTORY_JA.md) |
| 保存先を探す | [出力ファイル](docs/guides/PROJECT_STRUCTURE.md#output-files) · [本の復旧](docs/guides/BOOK_SWITCH_RECOVERY_JA.md) |
| エラーを解決する | [トラブルシューティング](docs/wiki/Troubleshooting-JA.md) · [サポートレポート](docs/support-report.md) |
| 処理を自動化する | [API リファレンス](docs/wiki/API-Reference-JA.md) · [全ルート](docs/wiki/API-Reference.md#routes) |
| モデルを比較する | [推奨モデル](docs/wiki/Which-Model-For-Your-Card-JA.md#推奨) · [測定結果](docs/wiki/Results-JA.md) · [バッチ処理の性能](docs/wiki/Batch-Generation-JA.md#調整) |
| プロンプトやアダプターを試す | [プロンプトの比較](docs/wiki/Prompts-and-Adapters-JA.md) · [アダプターの導入](docs/guides/ATTRIBUTION_ADAPTER_SETUP_JA.md) |
| 開発に参加する | [貢献の手引き](.github/CONTRIBUTING.md) · [プロジェクト構成](docs/guides/PROJECT_STRUCTURE.md) · [研究目標](GOALS.md) |
| 利用条件を確認する | [MIT ライセンス](LICENSE) · [第三者の権利表記](THIRD_PARTY_NOTICES.md) · [謝辞](#謝辞) |

## 謝辞

Alexandria Audiobook2 は、[Finrandojin の Alexandria](https://github.com/Finrandojin/alexandria-audiobook) から派生した研究用のプロジェクトです。[Ayush Naphade](https://github.com/aayushnaphade) は元のプロジェクトで人物像の生成、話者の別名処理、文脈を考慮したレビューを実装し、画面の不具合を修正しました。

- [Xiao Zhang](https://github.com/buddies/alexandria-audiobook) が演技指示の語彙集を提供しました。
- [Darkkingwill](https://github.com/Darkkingwill/alexandria-audiobook) が結合のキャンセル機能を追加し、「結果」画面の不具合を修正しました。
- [cjdell](https://github.com/cjdell/alexandria-audiobook) が AMD の内蔵 GPU に関する不具合を修正しました。
- [XinchaoGou](https://github.com/XinchaoGou/alexandria-audiobook) が推論モデルへのリクエスト形式、環境変数からのキーの読み込み、サーバープールの案を提供しました。
- スプライトシートには goemon-labs の [Pixel Grove](https://github.com/goemon-labs/pixel-grove) の素材を使用しています（CC0 1.0）。

[話者判定アダプター](HF_MODEL_GUIDE.md)のライセンスは Apache-2.0 です。モデルのライセンス、注釈付きテキスト、録音の出典は[研究に使用した資料](docs/guides/PROJECT_STRUCTURE.md#models-and-data)を参照してください。
