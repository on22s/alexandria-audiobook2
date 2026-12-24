# 声の説明と演技指示

[日本語ホーム](Home-JA.md) · [English](Voice-Reference.md)

VoiceDesign の `description` 欄は声そのものを、行の `instruct` 欄は感情・話し方・テンポを指定します。このページでは実際に効く書き方、代表的な語彙、実験で分かった注意点を日本語でまとめます。Part 1 の完全な語彙表と Part 2 の全実験テーブルはすべて[英語の Voice reference](Voice-Reference.md)に掲載しています。

## 使い分けの基本

| 入力欄 | 書く内容 | 例 |
|---|---|---|
| **説明** / **ルートの声の説明**（`description`） | 声域、音色、質感など声そのものの固定的な特徴 | `female mezzo-soprano, silky even tone, soft rounded edges, gentle clarity` |
| **演技** / `instruct`（行ごと） | その行だけの感情、話し方、勢い | `Sharp whispered warning, urgent and hushed.` |

英語の語句はモデルに直接渡す表現としてそのまま示しています。`description` に場面・行動・テンポまで混ぜると、声の同一性と演技がぶつかって声が安定しなくなります。

## 安定した声を作る基本式（解剖学・音響優先）

5 通りの書き方（解剖学・ペルソナ・音響技術語・感情のみ・場面設定、計 40 サンプル）をテストした結果、**声域と音響的な質感から書く方式がもっとも安定する**ことが分かりました。

> **[声域] + [音色・質感の語（2〜3 個）] + [トーンの形容詞]**
>
> 入れないもの：動作の動詞（`speaking`、`reading`）、速度語、場面・状況の説明

## 声そのものの代表的な語彙

まず声域（`bass`、`baritone`、`tenor`、`alto`、`mezzo-soprano`、`soprano`）を置き、次に 2〜3 個の明確な音色・質感を添えます。

| 系統 | 英語の例 | 意味の目安 |
|---|---|---|
| 滑らかさ・整い | `silky`, `even`, `soft`, `rounded`, `velvety`, `mellow` | 滑らか、均一、柔らか、丸み、落ち着いた響き |
| 明瞭さ・制御 | `precise`, `crystalline`, `balanced`, `crisp` | 正確、澄んだ輪郭、均整が取れた明瞭さ |
| 共鳴・威厳 | `dark`, `authoritative`, `firm`, `commanding`, `chesty`, `deep`, `resonant` | 重厚、威厳がある、引き締まった響き、胸の響き |
| 粗さ・地に足がついた響き | `grounded`, `full`, `husky`, `gravelly`, `raspy`, `gruff` | 安定感のある中音域、厚み、ハスキー、ざらつき |
| 軽さ・空気感 | `airy`, `breathy`, `thin`, `falsetto` | 空気感、息混じり、細さ、裏声 |
| 鼻・鋭さ | `nasal`, `twangy`, `sharp`, `strident` | 鼻にかかる、鋭い、耳に強く抜ける響き |

## 実験で分かった効く語・不安定になる語

VoiceDesign モデルでの比較テスト（Round 1・Round 2・Bright Tenor 検証）から、次の傾向が得られています。

| 語・組み合わせ | モデルの解釈・傾向 | 実用上の目安 |
|---|---|---|
| `silky`, `rounded`, `even` | 高い一貫性と聞きやすさ | ナレーションに最適 |
| `crystalline`, `precise`, `balanced` | 表現の幅を残しつつ安定 | バランスが最も良い |
| `dark`, `authoritative`, `firm`, `grounded`, `husky` | 重厚でぶれにくい声質 | 威厳ある男性声・落ち着いた声に向く |
| `bright`（単独） | 安定した明るい音色 | 単体なら使いやすい |
| `bright` + `youthful energy` などのエネルギー語 | 感情・ペースが大きく暴れる | **同じ `description` に混ぜない** |
| `sharp`（`forward-placed` と併用） | いらだった・不機嫌な口調になりやすい | 用途を選んで使う |
| `hollow`（`instruct` 内で使用） | 感情の空虚さではなく、息混じりのささやき・ため息寄りの音響として解釈される | 落胆を表したいときは `defeated` を使う |

**重要なポイント：** 単体では安定する 2 つの語でも、**音響的な語（声質）と行動・エネルギーの語（勢い・演技）を `description` 内に混ぜると矛盾して不安定になります**。音色は `description`、感情や勢いは `instruct` に分けてください。また全体として、女性声の方が男性声より一貫性が高い傾向がありました。

## 声の説明を書くときの 7 つのルール

1. **声域を最初に書く**（`bass`、`baritone`、`tenor`、`alto`、`mezzo-soprano`、`soprano`）。
2. **音色・質感の語を 2〜3 個だけ足す**（音響的な語のみ）。
3. **`description` に音響の語と行動・感情の語を混ぜない。**
4. **感情・話し方・ペースはすべて `instruct` に書く。**
5. **安定させたいときは「エネルギー語」**（`bright`、`sharp`、`piercing`）より**「制御語」**（`silky`、`even`、`precise`、`firm`）を優先する。
6. **曖昧な語を盛り込みすぎない。** 短く明確な記述の方が安定します（`warm` や `deep` を質感のアンカーなしで並べるとぶれやすくなります）。
7. **実際に試聴して確認する。** 女性声の方が安定しやすい傾向はありますが、どの声でも生成結果の試聴で判断してください。

## 行の感情と演技（`instruct`）

行の `instruct` では、感情（`cheerful`、`fearful`、`somber`、`seething`、`defeated`）、話し方（`whispered`、`clipped`、`measured`）、声の状態（`voice cracking`、`tight`、`strained`）を必要最小限で組み合わせます。ナレーションは `Neutral, even narration.` を基準にし、場面が変わるときだけ 1 つ修飾を添えます。体の動作や弱い修飾は避けてください。詳しい例は[台本生成：良い演技指示を書く](Script-Generation-JA.md#良い演技指示を書く)にあります。

## 完全な語彙表と実験データ

[英語の Voice reference](Voice-Reference.md)には、Part 1 の全 7 セクションの語彙表（音色・感情・話し方とペース・業界アーキタイプ・録音現場用語・拡張語彙・声種分類）と、Part 2 の全実験テーブル（Round 1、Round 2、Bright Tenor 検証、語別マッピング）がすべて掲載されています。
