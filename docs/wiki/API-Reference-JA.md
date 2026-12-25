# API ガイド

**声の保存 API の移行：** これまでガードなしで `/api/save_voice_config` を呼んでいたクライアントは移行が必要です。
編集の前に `GET /api/voice_config/snapshot` を取得し、
`{"revision": snapshot.revision, "book_token": snapshot.book_token, "voices": 変更内容}` を
`POST /api/voice_config/save` の本文として送ってください（現在の UI と同じ方法です）。
下の旧形式（声の設定を直接渡す）の例では、取得したスナップショットの `revision` と `book_token` を
クエリパラメータとして明示する必要があります。ガードがない場合や本の識別情報が古い場合は 409 になります。
その場合は現在の本を読み込み直して確認してから再試行してください。以前の本のために作ったデータを送る目的だけで、
新しいガードを取り直してはいけません。
詳細は [English migration notice](API-Reference.md) を参照してください。

[日本語ホーム](Home-JA.md) · [English](API-Reference.md)

UI の操作はすべて HTTP API からも実行できるため、スクリプトから自動化できます。このページでは普段よく使う操作を日本語でまとめ、Python / JavaScript での本全体のサンプルコードや細かい全仕様は[英語の API リファレンス](API-Reference.md)、自動生成された全 HTTP ルート一覧は[英語 README の Routes](../../README.md#routes)に掲載しています。起動中のアプリの `/docs` は対話式ドキュメント、`/openapi.json` は OpenAPI スキーマです。

## 基本

- **アドレス：** `http://127.0.0.1:<port>`。Pinokio は空きポートを選び、Docker は 4200 を使います。以下の例では `http://127.0.0.1:4200` を使っています。
- **認証：** 既定ではオフです。`ALEXANDRIA_AUTH_PASSWORD` を設定した場合はすべてのリクエストに HTTP Basic 認証（例：`-u alexandria:your-secret`）が必要です。詳しくは[認証と外部からのアクセス](../../README_JA.md#認証と外部からのアクセス)を参照してください。
- **バックグラウンド処理：** 時間のかかる処理はバックグラウンドで開始されます。`GET /api/status/<task>` で `running` が `false` になるまで確認するか、`GET /api/status/eta` で実行中タスクの進捗と残り時間を取得してください。リクエスト受付だけで完了と判断せず、成功・エラーログも確認してください。

`GET /api/status` を呼ぶと登録済みのすべてのタスク名を動的に一覧できます。

| task | 処理 |
|---|---|
| `script` / `batch_script` | 台本生成（単体・一括） |
| `review` / `batch_review` | レビュー（単体・一括） |
| `nicknames` / `cast_list` / `persona` / `voices` | 別名、配役一覧、ペルソナ、LoRA 声推薦 |
| `audio` / `drift_check` / `outlier_check` | 音声生成、声のずれ検査、音響外れ値スキャン |
| `speaker_review` / `speech_verification` / `word_timing` | 話者ラベル確認、音声検証、単語タイミング・文の間隔分析 |
| `audacity_export` / `chapter_export` / `m4b_export` | Audacity・章別・M4B の書き出し |
| `readalong_sidecar` / `readaloud_epub` | リード・アロング sidecar / EPUB 3 の作成 |
| `report_explanation` / `llm_test` / `lmstudio_optimize` | レポート説明、接続テスト、LM Studio 最適化 |
| `lora_training` / `lora_test` | 学習・試聴 |
| `voice_design` / `dataset_builder` | 声デザイン、データ生成 |
| `preparer` / `batch_preparer` / `voicelab` | データ準備・パイプライン |
| `benchmark` | ベンチマーク |

## 設定

```bash
# 現在の設定を読む（API キーは伏せられる）
curl http://127.0.0.1:4200/api/config

# 既定のプロンプト本文
curl http://127.0.0.1:4200/api/default_prompts

# 設定を保存（上で読んだ設定オブジェクト全体に変更を加えて送る）
curl -X POST http://127.0.0.1:4200/api/config \
  -H "Content-Type: application/json" \
  -d @config.json
```

## 台本生成

```bash
# 本をアップロードして現在の本にする
curl -X POST http://127.0.0.1:4200/api/upload -F "file=@mybook.txt"

# 現在の本から台本を生成（各フィールドは任意）
curl -X POST http://127.0.0.1:4200/api/generate_script \
  -H "Content-Type: application/json" \
  -d '{"first_person_narrator": null, "strip_front_matter": true, "start_over": false}'

# 進捗を確認
curl http://127.0.0.1:4200/api/status/script
curl http://127.0.0.1:4200/api/status/eta

# 台本をレビュー（よくある誤りを直す 2 回目のモデルパス）
curl -X POST http://127.0.0.1:4200/api/review_script
curl http://127.0.0.1:4200/api/status/review

# 現在の台本を取得
curl http://127.0.0.1:4200/api/annotated_script
```

`POST /api/generate_script` は直前にアップロードした本、または `POST /api/uploads/select` で選択した現在の本を処理します。一括アップロードで現在の本を切り替えずにソースだけ保存したい場合は `POST /api/upload?select_active=false` を使います。

## 声の割り当て

```bash
# 話者一覧と現在の声設定
curl http://127.0.0.1:4200/api/voices

# 声設定を保存（先に /api/voice_config/snapshot から revision と book_token を取得）
curl -X POST "http://127.0.0.1:4200/api/save_voice_config?revision=${REVISION:?Set originating revision}&book_token=${BOOK_TOKEN:?Set originating book token}" \
  -H "Content-Type: application/json" \
  -d '{"NARRATOR": {"type": "custom", "voice": "Ryan", "character_style": "calm, measured narration"}}'
```

### 声の設定フィールド

| 種類（`type`） | 必須フィールド | 任意フィールド |
|---|---|---|
| `custom` | `voice`（例：`"Ryan"`） | `character_style`, `seed` |
| `builtin_lora` | `adapter_id`（同梱アダプター ID）、`adapter_path`（`builtin_lora/<adapter_id>`） | `character_style`, `seed` |
| `clone` | `ref_audio`, `ref_text` | `seed` |
| `lora` | `adapter_id`（アダプター ID）、`adapter_path`（`lora_models/<adapter_id>`） | `character_style`, `seed` |
| `design` | `description` | `seed` |
| `ensemble` | `members`（話者名の配列） | |

別名（エイリアス）で別の話者の声を使うときは `{"alias_of": "ELENA"}` を指定します。保存済みバージョンを削除する場合は `DELETE /api/voices/{speaker}/versions/{version_id}?book_token=...` を使います（現在の本と一致する必要があり、適用中のタイムラインが参照しているバージョンは拒否されます）。

## ペルソナと状態タイムライン

```bash
# まだ声がない登場人物のペルソナを生成
curl -X POST http://127.0.0.1:4200/api/generate_personas \
  -H "Content-Type: application/json" \
  -d '{"new_only": true}'

# 登場人物が多い本：バッチ単位で処理
curl -X POST http://127.0.0.1:4200/api/generate_personas \
  -H "Content-Type: application/json" \
  -d '{"advanced": true, "batch_size": 40}'

curl http://127.0.0.1:4200/api/status/persona
curl -X POST http://127.0.0.1:4200/api/cancel_persona
```

高度なペルソナ生成では状態別ペルソナも作られます。1 つの状態を再生成するときは `speaker`、`state_version`、現在のスナップショットの `book_token` を `/api/generate_personas` へ送ります（年齢オーバーライドとの併用はできません）。未設定の話者へ空のタイムライン点リストを送る場合、`expected_timeline_revision` が `GET /api/voices/{speaker}/state_timeline` のリビジョンと一致すれば保存せずに成功します（リビジョン省略は `422`、古いリビジョンは `409`）。状態別ペルソナの詳しい契約は[英語の Personas セクション](API-Reference.md#personas)と[声の種類](Voice-Types-JA.md#人物の状態別ペルソナ)を参照してください。

## 音声生成と結合

```bash
# 全チャンク一覧
curl http://127.0.0.1:4200/api/chunks

# 1 チャンクを編集（text / instruct / speaker / pause_after の任意項目）
curl -X POST http://127.0.0.1:4200/api/chunks/5 \
  -H "Content-Type: application/json" \
  -d '{"text": "Updated dialogue", "instruct": "Excited, bright energy."}'

# 1 チャンクをレンダリング
curl -X POST http://127.0.0.1:4200/api/chunks/5/generate

# 複数チャンクをバッチ生成（ローカル TTS の高速経路）
curl -X POST http://127.0.0.1:4200/api/generate_batch_fast \
  -H "Content-Type: application/json" \
  -d '{"indices": [0, 1, 2, 3, 4]}'

# 複数チャンクを 1 行ずつ並列生成
curl -X POST http://127.0.0.1:4200/api/generate_batch \
  -H "Content-Type: application/json" \
  -d '{"indices": [0, 1, 2, 3, 4]}'

curl http://127.0.0.1:4200/api/status/audio

# 完成したオーディオブックへ結合
curl -X POST http://127.0.0.1:4200/api/merge
```

**エディターの取り消し（Undo）：** `DELETE /api/chunks/{index}` が返す `undo_token`、削除された `deleted` オブジェクト（`chunk` として送信）、元の `at_index` を **1,800 秒（30 分）以内**に `POST /api/chunks/restore` へ送ると削除を元に戻せます。レシートは同じ本の世代内で元の削除 1 回のみ有効で、期限切れ・改変・再送は `409` になります。

## 保存済みの台本と本の復旧

```bash
curl http://127.0.0.1:4200/api/scripts
curl -X POST http://127.0.0.1:4200/api/scripts/save \
  -H "Content-Type: application/json" -d '{"name": "my-novel"}'
curl -X POST http://127.0.0.1:4200/api/scripts/load \
  -H "Content-Type: application/json" -d '{"name": "my-novel"}'

# 読み取り専用：中断された保存・切り替え、退避証拠、復旧コマンド
curl http://127.0.0.1:4200/api/book/recovery
```

`GET /api/book/recovery` は何も変更せず、`status`（`clean` / `pending` / `migration_required` / `unreadable`）、ジャーナル段階、ロックの有無、退避フォルダーと受領書の状態、クラッシュ残骸の件数・バイト数、試す順序のコマンドを返します。詳しくは[本切り替えの復旧ガイド](../guides/BOOK_SWITCH_RECOVERY_JA.md)を参照してください。

## デザイナー（Voice Designer）

```bash
# 説明文から声をプレビュー
curl -X POST http://127.0.0.1:4200/api/voice_design/preview \
  -H "Content-Type: application/json" \
  -d '{"description": "A warm, deep male voice with a calm and steady tone", "sample_text": "Hello, how are you?"}'

# プレビューをデザインした声として保存
curl -X POST http://127.0.0.1:4200/api/voice_design/save \
  -H "Content-Type: application/json" \
  -d '{"name": "warm_narrator", "description": "A warm, deep male voice with a calm and steady tone", "sample_text": "Hello, how are you?", "preview_file": "preview_123.wav"}'

curl http://127.0.0.1:4200/api/voice_design/list
curl -X DELETE http://127.0.0.1:4200/api/voice_design/<voice_id>
```

## LoRA 学習

[LoRA 学習ガイド](Training-Guide-JA.md)に沿ってデータセットを用意します。

```bash
curl -X POST http://127.0.0.1:4200/api/lora/upload_dataset -F "file=@dataset.zip"
curl http://127.0.0.1:4200/api/lora/datasets
curl -X POST http://127.0.0.1:4200/api/lora/train \
  -H "Content-Type: application/json" \
  -d '{"name": "soldier_voice", "dataset_id": "gruff_soldier", "epochs": 5, "lr": 1e-6, "lora_r": 32, "lora_alpha": 128, "batch_size": 1, "gradient_accumulation_steps": 8, "language": "english"}'
curl http://127.0.0.1:4200/api/status/lora_training
curl http://127.0.0.1:4200/api/lora/models
```

`dataset_id` は実際の ID に置き換え、`language` はデータに一致させます（日本語なら `japanese`）。**`lr` を `5e-6` に上げないでください**。

## Dataset Builder

[プロジェクト、行の定義、個別・一括生成、学習データへの保存の API（英語）](API-Reference.md#dataset-builder)を参照してください。メタデータ変更と行更新は既存の生成状態・音声を保持します。`ref_index` で学習用の参照を選びます。Emotion は音声生成のプロンプトで、学習ラベルではありません。

## ダウンロードと書き出し

```bash
# 結合済みの MP3 をダウンロード
curl http://127.0.0.1:4200/api/audiobook --output audiobook.mp3

# Audacity 向け書き出し：開始 → 完了待ち → ZIP ダウンロード
curl -X POST http://127.0.0.1:4200/api/export_audacity
curl http://127.0.0.1:4200/api/status/audacity_export
curl http://127.0.0.1:4200/api/export_audacity --output audacity_export.zip
```

## 生成音声の任意の検証

構成 API で `tts.speech_verification: {"enabled": true}` を保存すると、以降の生成テイクを英語モノラル音声向けに CPU 版 whisper.cpp で検証できます（既定オフ、自動ダウンロードなし）。保存済みテイクの個別再検査は `POST /api/chunks/{index}/speech_verification` に `expected_book_token`、`expected_uid`、`expected_audio_revision` を付けて送り、取り消しは `POST /api/speech_verification/cancel`、状態確認は `GET /api/status/speech_verification` です。

## 完全な例と全ルート一覧

Dataset Builder の詳細な curl 例、Python / JavaScript による本全体の自動処理コード、および生成音声検証の完全な仕様はすべて[英語の API リファレンス](API-Reference.md)にまとまっており、全 HTTP ルートの自動生成一覧は[英語 README の Routes](../../README.md#routes)で確認できます。
