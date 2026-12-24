# ML-ModelControl

「機械学習を全て GUI 上で行う」アプリのうち, 「モデルの作成・選定」の段階を担うライブラリ. モデルの部品を登録簿として持ち, 部品をつないだ定義から PyTorch の `nn.Module` を組み立てる. この段階の画面のアプリは [ML-CreateArchitecture](https://github.com/victor-von-pooh/ML-CreateArchitecture).

## できること

PyTorch (と互換のライブラリ) で作れるモデルの部品を登録簿として持ち, 部品をつないだ定義 (YAML か JSON) から `nn.Module` を組み立てる.

- 次のものを, 同じ形の部品として扱う: `nn.Linear` のような層, 足し算や連結のような演算, PyTorch Geometric のグラフニューラルネットワークの層, Hugging Face の学習済みのモデル
- 分岐と合流のあるモデル (残差接続, 複数の入力と出力) を定義できる
- 定義を確認し (部品の名前, 引数, つなぎ方), 各部品の出力の形とパラメータ数を推定する. 結果は部品ごとに返す
- 学習済みのモデルを部品にして, 一部だけを学習する設定 (凍結, ゼロ初期化, 外部の重みの読み込み, 重みの共有) を定義に書ける
- 自作の部品を登録すると, 定義に書ける. 保存した定義は, 別の定義の中で部品 (部分モデル) として使える
- 例の定義を同梱する (`list_examples`, `load_example`): 全結合, CNN, LSTM, Transformer, BERT, GCN, U-Net, 点群, VAE, GAN, 拡散モデル, 方策, 表データのオートエンコーダーなど
- 定義と同じ計算をする Python のコードを書き出す. 学習済みの重みのライセンスを配布元から読み取る

## どのアプリから使われるか

| 相手 | 使うもの |
| --- | --- |
| ML-CreateArchitecture (モデルの作成・選定) | 部品の一覧 (`describe_units`), 定義の確認と形の推定 (`validate`, `infer`), 定義の読み書き, 同梱の例, 学習済みの重みのライセンスに関する警告 |
| ML-Found の学習のスクリプト (ML-Quest の雛形を含む) | 定義から `build_model` でモデルを組み立てる. ML-Found は定義を実験の出力先にコピーする |
| ML-Inference, ML-Provide | 実験にコピーした定義から, 推論に使うモデルを組み立てる. 自作の部品は `register_units_from` で読み込む. 学習済みの重みについては, 推論パッケージにコピーしてよいか (ライセンス) と重みのリビジョンを `pretrained_info` で読む |

## 導入

```bash
git clone https://github.com/victor-von-pooh/ML-ModelControl.git
cd ML-ModelControl
python -m venv .venv
source .venv/bin/activate
pip install -e .                 # 使うだけの場合
pip install -e ".[dev]"          # テスト (pytest) も動かす場合
pip install -e ".[dev,all]"      # 外部のライブラリの部品も全て使う場合 (ライブラリごとに [geometric], [timm] なども選べる)
```

- PyPI には公開していないので, clone したディレクトリから入れる. 別の環境 (学習のプロジェクトの仮想環境など) に入れる場合は, `pip install -e <clone したディレクトリ>` か `pip install "ml-modelcontrol @ git+https://github.com/victor-von-pooh/ML-ModelControl.git"` を使う (追加の依存を付ける場合は `ml-modelcontrol[geometric] @ git+...`)
- PyTorch は, 先に [PyTorch の手順](https://pytorch.org/get-started/locally/) に従って, 環境 (CPU, CUDA) に合うものを入れておく. そうすると, 容量の大きい PyTorch を入れ直さずに済む
- CI (ubuntu の上で, CPU の PyTorch) で動作を確認しているのは, Python 3.10 (外部のライブラリの部品を入れない場合) と 3.13 (全て入れた場合) の 2 つ. 他の版は確認していない. PyTorch Geometric は Python 3.15 では読み込めない (ライブラリ側の問題). グラフの部品を使う場合は 3.13 までを使う

## 使い方

モデルの定義を YAML で書く (書き方は [docs/DESIGN.md](docs/DESIGN.md) の「モデルの定義の形」).

```yaml
# model.yaml
format_version: 1
name: residual_mlp
inputs:
  x: {shape: [4, 16]}
nodes:
  fc1: {unit: nn.Linear, params: {in_features: 16, out_features: 16}, inputs: x}
  act: {unit: nn.ReLU, inputs: fc1}
  add: {unit: op.Add, inputs: {xs: [x, act]}}
  head: {unit: nn.Linear, params: {in_features: 16, out_features: 3}, inputs: add}
outputs:
  logits: head
```

```python
import torch
from ml_modelcontrol import (
    build_model, describe_units, dump_spec, export_python, get_unit, infer,
    load_spec, validate
)

issues = validate("model.yaml")          # エラーと注意 (ノードごと)
result = infer("model.yaml")             # ノードごとの出力の形とパラメータ数
model = build_model("model.yaml", seed=0)  # nn.Module (GraphModel)
logits = model(torch.zeros(4, 16))       # 入力は定義の順に位置で渡すか, 名前のキーワードで渡す
units = describe_units()                 # 部品の一覧 (引数とポートの説明付き. JSON にできる辞書)
unit = get_unit("nn.Linear")             # 1 つの部品 (UnitSpec. 引数は unit.params)
spec = load_spec("model.yaml")           # 定義の辞書 (形式のバージョンを今のバージョンに変換したもの)
text = dump_spec(spec)                   # キーの順を固定した YAML の文字列 (パスを渡すと保存)
code = export_python("model.yaml")       # 同じ計算をする Python のコード (下を参照)
```

学習したモデルの一部だけを計算する場合は, `model.compute(値の辞書, 出力の名前)` を使う. 値は入力のほか, 途中のノードの出力ポートにも渡せる (指定の仕方は, 定義の入力元と同じく `ノード` か `ノード:ポート`). 求める出力に必要なノードだけを計算し, 結果を出力の名前の辞書で返す. 重みはそのモデルのものを使う. 例えば, 学習した VAE の例 (`vae`) で, 潜在変数から復号器だけを計算する場合は `model.compute({"z": z}, "recon")["recon"]` と書く. 2 タワーモデルの例 (`two_tower_retrieval`) で, アイテムの埋め込みだけを前もって計算する場合は `model.compute({"item": item}, "item_embedding")` と書く. 必要な入力が渡されていない場合は `ValueError` になり, どの出力にどの入力が必要かをエラーの文に添える. 書き出したコードには `compute` が無い (書き出すのは全体の `forward` だけ).

`validate`, `infer`, `build_model`, `export_python` は, ファイルのパスの代わりに定義の辞書 (`load_spec` で読んだものや, 手で作ったもの) も受け付ける. `load_spec` は読み込みとバージョンの変換だけをし, エラーは確認しない (確認は `validate` が行う).

公開している名前は `ARG_NAMES`, `GraphModel`, `LICENSE_STATUS_NAMES`, `SpecError`, `TEMPLATE_ARGS`, `UNKNOWN_REASON_NAMES`, `UNKNOWN_REASON_STEPS`, `adapt_example`, `build_model`, `classify_license`, `clear_pretrained_cache`, `describe_spec_units`, `describe_units`, `dump_spec`, `embed_subgraph`, `example_args`, `export_python`, `file_weights_info`, `get_unit`, `hub_weights_info`, `infer`, `list_examples`, `load_example`, `load_spec`, `pretrained_info`, `register_unit`, `register_units_from`, `validate`, `__version__`.

学習済みの重みを読むノードのライセンスは, `pretrained_info("hf.AutoModel", {"model_name": "google-bert/bert-base-uncased"})` で取得する. 情報は配布元から読む (Hugging Face のモデルカード. timm と segmentation_models_pytorch の重みでは, ライブラリが参照する Hugging Face のリポジトリ). 返す値は次の通り: `status` (`commercial`, `noncommercial`, `unknown`), `unknown` の理由の印 (`unknown_reason`. 理由の句は `UNKNOWN_REASON_NAMES`, 確認の手順の文は `UNKNOWN_REASON_STEPS`), 分類の元 (`basis`. 配布元の記載なら `source`, 使う人の記載なら `user`), 警告するか (`alert`), 画面に出す説明 (`message`), 情報の出どころ (`source`), 推論パッケージにコピーしてよいか (`redistributable`), 読んだリビジョン (`pinned_revision`), 表示の義務 (`attribution`), クレジット表記の例 (`credit`), 重みの大きさ (`size_bytes`), パラメータの数 (`num_params`), 配布元のページ (`url`. torchvision ではモデルの文書のページ). 重みを読まないノードでは `None` を返す. ノードの `weights` で重ねる外部の重みのライセンスは, 重みを読まずに, `weights` の `path` なら `file_weights_info(path, license)`, `hub` なら `hub_weights_info(hub, revision, fetch, file)` で同じ形の情報を取得する (`weights_report` の `license` と同じもの). torchvision の重みには機械で読めるライセンスの情報が無いので, `unknown` になる. ただし重みの大きさ, パラメータの数, torchvision の文書のページは, ネットワークを使わずに torchvision が持つ重みの情報から返す. Hugging Face からの取得にはネットワークを使い, 結果はプロセスの中にキャッシュする. 非公開のモデルと利用申請が必要なモデルは, 環境変数 `HF_TOKEN` のトークンで読む. `HF_HUB_OFFLINE=1` のときはネットワークを使わない. 詳しくは docs/DESIGN.md の「学習済みの重みのライセンス」.

`validate` が返す 1 件は, `{severity, code, message, node, location, subgraph}` の辞書. `severity` は `error` か `warning`. `code` は `missing_param` のような決まった英字の識別子. `location` は `params.out_features` のようなエラーの場所. 部分モデルの中のエラーでは `node` が `None` になり, `subgraph` に部分モデルの名前が入る.

`build_model` と `export_python` は, エラーのある定義に対して `SpecError` を投げる (`error.issues` に, `validate` と同じ形でエラーの一覧が入る). 定義のファイルを読めない場合は, 次の例外を投げる: YAML のエラーやライブラリより新しいバージョン (`format_version`) などでは `ValueError`, ファイルが無い場合は `FileNotFoundError`. `infer` と `load_spec` も同じ例外を投げる. `validate` は例外を投げず, どちらも `invalid_spec` のエラーとして返す. 組み立てたモデルの計算の途中で部品がエラーを出した場合は, どのノードで起きたかをエラーに添える (Python 3.11 以上).

`infer` は, 定義にエラーがあっても計算する. エラーのあるノード (入力元の無いポート, 引数のエラー, 部品を作れないものなど) と, その先のノードだけを除く. 組み立ての途中でも形を確認できるようにするため. このとき `ok` は `false` になる. 除いたノードの `status` は `error` (エラーの文付き) か `skipped` で, `params` は計算できた部分の合計になる. `build_model` と `export_python` は, エラーのある定義からは作らない. 引数の組み合わせによっては, 形の推定では分からず, 組み立てで失敗するものがある (学習済みの重みとクラスの数など). これは `validate` が `invalid_combination` のエラーとして返す.

外部のライブラリの部品は, そのライブラリを入れると使える. 入っていない場合は, 部品の一覧に「使えない」と表示し, 理由と入れ方を添える.

| 追加の依存 | 部品 |
| --- | --- |
| `geometric` | PyTorch Geometric のグラフの層 (`pyg.GCNConv`, `pyg.MeanAggregation` など) |
| `huggingface` | Hugging Face のモデル (`hf.AutoModel`, `hf.AutoModelForSequenceClassification`, `hf.AutoModelForImageClassification`, 画像モデルの本体の `hf.AutoVisionModel`, 音声の `hf.AutoAudioModel` と `hf.AutoModelForAudioClassification`, 音声を刻みごとに分類する `hf.AutoModelForAudioFrameClassification`, 音声から文への `hf.AutoModelForSpeechSeq2Seq` と CTC の `hf.AutoModelForCTC`, 文から文への `hf.AutoModelForSeq2SeqLM`, 画像から文への `hf.AutoModelForImageTextToText` など) |
| `torchvision` | torchvision の層 (`tv.DeformConv2d`, `tv.SqueezeExcitation` など) と, 名前で作るモデル (`tv.Model`: `name: resnet18`) |
| `timm` | timm の層 (`timm.Mlp`, `timm.Attention`, `timm.DropPath` など) と, 名前で作るモデル (`timm.Model`: `model_name: vit_base_patch16_224`) |
| `torchaudio` | 音声の変換 (`audio.MelSpectrogram`, `audio.MFCC` など) とモデル (`audio.Conformer` など) |
| `einops` | `einops.Rearrange`, `einops.Reduce`, `einops.EinMix` |
| `kornia` | 画像の拡張, フィルタ, 色の変換 (`kornia.RandomHorizontalFlip`, `kornia.Normalize` など. 拡張のクラスと名前が同じ別のクラスは, `kornia.enhance.Normalize` のようにモジュールの名前を挟む) |
| `monai` | 医用画像のネットワークと部品 (`monai.UNet`, `monai.SwinUNETR` など) |
| `smp` | 画像の領域分割のモデル (`smp.Unet`, `smp.FPN` など. segmentation_models_pytorch) |

学習済みの重みを読む引数 (Hugging Face の `pretrained`, `tv.Model` の `weights`, `timm.Model` の `pretrained`, `smp` の `encoder_weights` など) は, 形の推定 (`infer`) では重みを読まない値に置き換える (組み立てでは書いた値のまま使う). Hugging Face のモデルは, `params` の `model_name` にモデルの名前かローカルのパスを書く. 外部のコード (`trust_remote_code`) は使わない.

同梱した例のモデルの定義は, `list_examples()` で一覧にし, `load_example("cnn_classifier")` で読み込める. 例は次の通り.

- 全結合, 残差, 部分モデル (残差のブロック) を重ねたもの (`stacked_blocks`)
- CNN, LSTM, Transformer のエンコーダー, GCN
- BERT の分類 (Hugging Face の BERT と, 部品から組んだ小さな BERT)
- 既製の重みの画像の分類 (`pretrained_image_classifier`. ImageNet で学習した torchvision の resnet18 の後ろに, 分類する全結合の頭を置く)
- 既製の重みの画像の回帰 (`pretrained_image_regressor`. 画像の分類の例と同じ resnet18 の後ろに, 値を 1 つ出す全結合の頭を置く)
- 既製の重みの音声の分類 (`pretrained_audio_classifier`. Hugging Face の Whisper の最も小さいモデルのエンコーダーの後ろに, フレームで平均し, バッチ正規化でそろえてから分類する全結合の頭を置く. 入力は, ML-EDA で同じモデルの特徴を取り出して書き出した `input_features`)
- 既製の重みの文字起こし (`pretrained_speech_to_text`. Hugging Face の Whisper の最も小さいモデルを頭ごとそのまま使い, 音声と教師の並び `decoder_input_ids` から次の番号の語彙ごとのロジットを出す. 頭を作り直さないので, 微調整の前のモデルとも比べられる)
- 既製の重みの CTC の文字起こし (`pretrained_speech_to_text_ctc`. Hugging Face の wav2vec 2.0 を英語の文字起こしに微調整したモデル facebook/wav2vec2-base-960h を頭ごとそのまま使い, 波形 `input_values` から時間の刻みごとの語彙のロジットを出す. 教師の並びは要らない. 正解の文の手順の戻し方が CTC のデータセットで使う)
- 既製の重みの時間の区間 (`pretrained_audio_segments`. Hugging Face の wav2vec 2.0 の事前学習のモデル facebook/wav2vec2-base の本体の後ろに, 隠れ層の特徴ごとにそろえるバッチ正規化と, 刻みごとに分類する全結合の頭を置く. 波形 `input_values` から時間の刻みごとのクラスのロジットを出し, 話している区間などを出す課題で使う)
- 既製の重みの翻訳 (`pretrained_text_to_text`. Hugging Face の日本語から英語への翻訳のモデル Helsinki-NLP/opus-mt-ja-en (Marian) を頭ごとそのまま使い, 元の文の番号の並びと教師の並び `decoder_input_ids` から次の番号の語彙ごとのロジットを出す. 文字起こしの例と同じく, 微調整の前のモデルとも比べられる)
- 既製の重みの画像の説明文 (`pretrained_image_to_text`. Hugging Face の ViT と GPT-2 を組んだモデル nlpconnect/vit-gpt2-image-captioning を頭ごとそのまま使い, 画像と教師の並び `decoder_input_ids` から次の番号の語彙ごとのロジットを出す. 文字起こしの例と同じく, 微調整の前のモデルとも比べられる)
- 役割ごとの雛形: VAE, GAN の生成器と識別器, 拡散モデルのノイズの予測, 対照学習のエンコーダー, 推薦の 2 タワーモデル, 強化学習の方策と価値, 表データのオートエンコーダー (`tabular_autoencoder`), 表データの効果を見積もる T-learner (`tabular_uplift`), 処置を入力に入れて効果を見積もる S-learner (`tabular_uplift_s`), 値段を入力に入れて売れ行きを予測するもの (`tabular_price`), 将来の需要の分位点を予測するもの (`tabular_demand`)
- 画像の領域分割 (U-Net), 点群の予測 (観測した点から決まった数の点を出す), 点群の分類 (PointNet の形で点群を読み, クラスごとのスコアを出す)
- 音声の雑音の除去 (`denoise_audio`. 一から学ぶ. 間を空けて広い範囲を見る 1 次元の畳み込みで差分を推定し, 入力の波形に足して同じ形の波形を返す)

役割ごとの雛形には, 学習の step で行うことを説明に書いてある. 自分のモデルを書き始めるときの元にできる. 役割ごとの雛形と, 領域分割, 点群, 雑音の除去の例は, データの大きさに合わせて書き換えられる. `adapt_example("tabular_autoencoder", {"features": 12})` のように値を名前で渡すと (入力の幅, クラス数, 点の数など), 関わるノードの引数と入力の形をそろえて書き換えた定義を返す. 書き換えられる名前と今の値は, `example_args(名前)` で分かる.

`export_python("model.yaml")` で, 同じ計算をする `nn.Module` のクラスを Python のコードとして書き出せる (`state_dict` のキーは `build_model` と同じ). 書き出したコードは, このライブラリが無くても動く. 演算 (`op.Add` など) と Hugging Face の部品は, クラスの定義をコードにコピーするため. ただし外部のライブラリ (PyTorch Geometric, timm など) の部品を使う場合は, そのライブラリが必要. `export_python(..., standalone=False)` にすると, コピーせずに `from ml_modelcontrol import ops` などで読み込む. `path` を渡すとファイルに保存し, `class_name` で本体のクラス名 (既定は `Model`) を変えられる. 自作の部品は, 登録したクラスのモジュールから読み込む行を書く. そのため, 関数の中や, 実行したスクリプトの中で定義したクラスは書き出せない.

保存したモデルの定義は, 別の定義の中で 1 つの部品 (部分モデル) として使える. `embed_subgraph(spec, "block", "block.yaml")` で定義の `subgraphs` にコピーし, ノードの `unit` に `sub.block` と書く. 部分モデルの入力は全て必須の入力ポートになり (入力の順に位置で渡す), 出力は出力ポートになる. 部分モデルは引数が無い. 同じ部分モデルを何度使っても, 重みは別々になる. 元のファイルを参照せずにコピーするので, 1 つのファイルだけで組み立てられる. 元の定義を直した後でコピーし直す場合は, `replace=True` を付ける. 書き方は [docs/DESIGN.md](docs/DESIGN.md) の「部分モデル」.

```yaml
# block.yaml (入力 1 つ, 出力 1 つの残差のブロック. 入力の shape は書かなくてよい)
format_version: 1
name: block
inputs:
  x: {}
nodes:
  fc: {unit: nn.Linear, params: {in_features: 16, out_features: 16}, inputs: x}
  act: {unit: nn.ReLU, inputs: fc}
  add: {unit: op.Add, inputs: {xs: [x, act]}}
outputs:
  out: add
```

```python
from ml_modelcontrol import describe_spec_units, dump_spec, embed_subgraph

spec = embed_subgraph("model.yaml", "block", "block.yaml")  # コピーした定義 (辞書)
spec["nodes"]["b1"] = {"unit": "sub.block", "inputs": "add"}
spec["nodes"]["head"]["inputs"] = "b1"  # add と head の間に部分モデルを挟む
units = describe_spec_units(spec)        # 部分モデルの部品の一覧 (describe_units() に足して使う)
dump_spec(spec, "model_with_block.yaml")  # コピーした定義を別の名前で保存
```

部分モデルの出力が 1 つなら, ノードの名前だけで入力元に指定できる. 2 つ以上なら, 「ノードの名前:出力の名前」で選ぶ.

学習済みのモデルを部品にして, 新しい層だけを学習する設定は, 定義のバージョン 2 (`format_version: 2`) でノードに書く. 書ける項目は次の通り.

- `train: false`: 凍結する. 部分モデルのノードなら, 中の全てを凍結する
- `eval_mode: true`: BatchNorm の統計と Dropout を, 評価モードのままにする. 凍結とは別に選ぶ
- `zero_init: true` か `[weight]`: 0 で初期化する. 足した枝の最後の層に使う
- `weights`: 外部の重みの一部を読み込む. 読み込み元は `path`, `hub` と `file`, `unit` と `params` のどれか. `remap` で `{from: "model.blocks.", to: "nodes."}` のように接頭辞を付け替える. 番号をずらす場合だけ, `{pattern: ..., to: ..., offset: -6}` の正規表現を使う. `strict` は既定で真
- `share`: 同じパラメータを使う. ノードの名前を書くとノード全体を, `{weight: embed.weight}` と書くとパラメータごとに共有する

`build_model` は外部の重みを読み込み, 重みの数を `model.weights_report` に返す (読み込めた重み, 形の違う重み, 新しい重み, 使わない重み). Hugging Face と学習済みの部品から読んだ場合は, ライセンスも返す. ファイルから読んだ場合は, 出どころが分からないもの (`unknown_reason` が `local_file`) として返す. 学習した重みを後から `load_state_dict` で読む場合は, `build_model(..., load_weights=False)` とする. 読み込める重みのファイルは, 定義のディレクトリ (か `base_dir`) と, 環境変数 `ML_MODELCONTROL_WEIGHTS_DIRS` のディレクトリの中にあるものだけ. 大きさの上限は既定で 4 GiB (`ML_MODELCONTROL_WEIGHTS_MAX_BYTES`). `torch.load` は `weights_only=True` で読む (PyTorch 2.6 以上). `dump_spec` は, 書ける最も低いバージョンで保存する. バージョン 2 とバージョン 3 の項目を使わない定義はバージョン 1, バージョン 2 の項目だけを使う定義はバージョン 2 になる. 書き方は [docs/DESIGN.md](docs/DESIGN.md) の「パラメータの状態」.

```yaml
format_version: 2
nodes:
  backbone: {unit: sub.encoder, inputs: x, train: false, eval_mode: true,
             weights: {path: base.pt, remap: [{from: "model.", to: "nodes."}], strict: false}}
  head: {unit: nn.Linear, params: {in_features: 16, out_features: 3}, inputs: backbone, zero_init: true}
```

`nn.TransformerEncoder` のように, 別の部品を引数に取るクラスがある. その引数 (部品の一覧での種類は `unit`) には, 部品の名前と引数を書く (定義のバージョン 3). この部品は `__init__` で作って渡すだけで, 入力ポートにはならない. 書き方は [docs/DESIGN.md](docs/DESIGN.md) の「引数に書く部品」.

```yaml
format_version: 3
nodes:
  enc:
    unit: nn.TransformerEncoder
    params:
      encoder_layer: {unit: nn.TransformerEncoderLayer, params: {d_model: 16, nhead: 4, batch_first: true}}
      num_layers: 2
    inputs: {src: x}
```

自作の部品は, `register_unit(MyBlock, name="my.Block")` で登録すると, 定義の `unit` に書ける. 登録のときの指定は次の通り.

- `forward` が複数の値を返す場合は, `outputs=["a", "b"]` でポートの名前を付ける
- 属性や辞書のキーで値を返す場合は, `outputs={"logits": ["logits"], "last": ["hidden_states", -1]}` のようにポートごとの取り出し方を書く
- 引数の説明と範囲は, `notes={"hidden": {"description": "中間の大きさ", "minimum": 1}}` のように付けられる
- 名前の先頭には, 組み込みの部品の接頭辞 (`nn.`, `op.`, `sub.` など) を使えない

画面 (ML-CreateArchitecture) や推論のアプリで自作の部品を使う場合は, 部品をモジュールに宣言し, そのモジュールの名前をアプリの起動の設定に書く. アプリは起動のときに `register_units_from(["my_lab.units"])` で読み込み, モジュールごとの部品の名前を `{"my_lab.units": ["my.Block", ...]}` のように返す. モジュールでは, 次のどちらかで部品を宣言する.

- `UNITS = [MyBlock, {"cls": MyPair, "name": "my.Pair", "outputs": ["a", "b"]}]` (クラスか, `register_unit` の引数の辞書の並び)
- `def register_units(register): register(MyBlock, name="my.Block")` の関数

部品の一覧 (`describe_units`) の `module` には, 宣言したモジュールの名前が入る. 起動の設定に書いたモジュールは, 読み込んだときに任意のコードとして動く. そのため, 信頼できるものだけを書く. モデルの定義に登録されていない名前が書かれていても, そこから何かを読み込むことはしない. その定義は, 確認で「この部品 (...) は登録されていません。自作の部品なら登録してください」のエラーになる. 詳しくは docs/DESIGN.md の「自作の部品のモジュール」.

### ML-Found で学習する

組み立てたモデルは普通の `nn.Module` なので, PyTorch の学習の基盤 [ML-Found](https://github.com/victor-von-pooh/ML-Found) の `Trainer` にそのまま渡せる. 定義のファイルの場所を学習のプロジェクトの config の `model.spec` に書き, 学習スクリプトで組み立てる. ML-Found は学習を始めるときに, `model.spec` の定義を実験の出力先へ `model_spec.yaml` としてコピーする. 定義の場所と中身の sha256 は, `source.yaml` の `model_spec` に残す (ML-Found の docs/FORMAT.md). そのため, 後から同じモデルを作って重みを読み込める.

学習のプロジェクト (`configs/default/train.yaml`, `configs/experiment/train.yaml`, 学習スクリプトを置くディレクトリ) の作り方は, ML-Found の README の「使い方」にある. ここでは, その学習スクリプトでモデルの定義を使う部分を示す.

1. 学習のプロジェクトの仮想環境に, ML-Found とこのライブラリを入れる

    ```bash
    pip install "ml-found @ git+https://github.com/victor-von-pooh/ML-Found.git"
    pip install "ml-modelcontrol @ git+https://github.com/victor-von-pooh/ML-ModelControl.git"
    ```

2. モデルの定義を学習のプロジェクトの中 (下の例では `models/`) に置く. 例から始める場合は次のように保存する

    ```python
    from ml_modelcontrol import dump_spec, load_example

    dump_spec(load_example("mlp"), "models/mlp.yaml")  # 16 次元の入力から 3 クラス
    ```

3. 学習のプロジェクトにある default の config で, `model.spec` に定義のファイルの場所を書く (ML-Found は, この項目が指す定義を実験の出力先にコピーする)

    ```yaml
    # configs/default/train.yaml
    experiment:
      name: mlp
      seed: 0
    model:
      spec: models/mlp.yaml    # 学習のプロジェクトのディレクトリからの相対パス
    ```

4. 学習スクリプトで定義から組み立てて学習する

    ```python
    # train.py (学習のプロジェクトのディレクトリに置く)
    from pathlib import Path

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from ml_found import Trainer, load_project_config, start_experiment
    from ml_modelcontrol import build_model, infer

    PROJECT_DIR = Path(__file__).resolve().parent


    def step(model: nn.Module, batch: tuple, phase: str) -> dict:
        # 1 バッチの loss と指標 (ML-Found が平均して記録する)
        x, y = batch
        logits = model(x)
        loss = nn.CrossEntropyLoss()(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        return {"loss": loss, "acc": acc}


    # config (default に experiment と「項目=値」を重ねたもの) と差分
    cfg, diff = load_project_config(str(PROJECT_DIR))

    # 定義から組み立て (引数の不足などのエラーは, 実験の出力先を作る前に
    # SpecError で止まる)
    spec_path = PROJECT_DIR / cfg.model.spec
    model = build_model(spec_path, seed=cfg.experiment.seed)

    # 形のエラー (in_features の食い違いなど) は組み立てでは分からないので,
    # 形の推定で学習を始める前に確認する
    shapes = infer(spec_path)
    if not shapes["ok"]:
        errors = [
            f"{name}: {node['error']}"
            for name, node in shapes["nodes"].items() if node["status"] == "error"
        ]
        raise SystemExit("形を計算できません\n" + "\n".join(errors))

    # 実験を始める (ML-Found が定義を出力先の model_spec.yaml にコピーする)
    experiment = start_experiment(cfg, diff, str(PROJECT_DIR))

    # データ (ここでは乱数. 実際は学習のプロジェクトのデータ)
    x = torch.randn(256, 16)
    y = torch.randint(0, 3, (256,))
    train_loader = DataLoader(TensorDataset(x[:192], y[:192]), batch_size=32)
    valid_loader = DataLoader(TensorDataset(x[192:], y[192:]), batch_size=32)

    trainer = Trainer(model, experiment, step)
    history = trainer.fit(train_loader, valid_loader)
    ```

`experiment.run_dir` は実験の出力先 (`Path`) で, 学習のプロジェクトのディレクトリの下の `outputs/<experiment.name>/<日付>/<時刻>/` になる. ML-Found は, 学習した重みを `state_dict` として `final_model.pt` に保存する. 後から読み込む場合は, まず `source.yaml` の `model_spec` の `status` が `copied` であることを確認する. そのうえで, コピーした定義で組み立ててから重みを読み込む. 定義をコピーできなかった場合 (学習のプロジェクトの外を指すパスやリンクなど) は, `status` が `copied` にならず, `model_spec.yaml` も作られない.

```python
# 後から読み込む (パスは学習のプロジェクトのディレクトリから. 日時は実験ごとに違う)
import torch
from ml_modelcontrol import build_model

run_dir = "outputs/mlp/<日付>/<時刻>"   # 実際の実験のディレクトリに置き換える
model = build_model(f"{run_dir}/model_spec.yaml")
model.load_state_dict(torch.load(f"{run_dir}/final_model.pt"))
```

- 出力が 1 つの定義から作ったモデルはテンソルを返し, 出力が複数の場合は出力の名前の辞書を返す. `step` では `logits = model(x)` か, 出力が複数なら `logits = model(x)["logits"]` のように受け取る
- 入力は, 定義の `inputs` の順に位置で渡すか, 名前をキーワードにして渡す
- 学習済みの重みを読む部品 (`pretrained: true` など) は, `build_model` のときに重みを取得する. 後から読み込むときも重みを取得してから, `final_model.pt` の重みで上書きする (ネットワークと時間が必要)
- 学習スクリプトは, 実行した時点で学習のプロジェクトにある定義のファイルから組み立てる. 前の実験と同じモデルで学習し直したい場合は, その実験の `model_spec.yaml` を学習のプロジェクトの定義のファイルにコピーしてから起動する

GUI のアプリと合わせて使う方法は次の通り (どちらも任意).

- ML-CreateArchitecture (このライブラリの部品を画面で組み立てるアプリ) で保存した定義は, 学習のプロジェクトの中にコピーして使う. コピー元は, アプリの保存先 (ML-CreateArchitecture の README を参照) か, 画面の「YAML」でダウンロードしたファイル. 定義を直した場合は, コピーし直す
- [ML-Dashboard](https://github.com/victor-von-pooh/ML-Dashboard) (ML-Found の実験を見て, 学習を起動するアプリ) から学習を起動する場合は, 学習のプロジェクトの仮想環境にこのライブラリも入れておく. 「この設定でもう一度起動」で起動し直す場合も, 上と同じく, 実行した時点の定義のファイルから組み立てる

## 文書

- [docs/DESIGN.md](docs/DESIGN.md): 今の設計と決まり. 他のリポジトリとの約束 (モデルの定義の形とバージョン) も書く
- [CODING_STYLE.md](CODING_STYLE.md): コードの書き方
- [CLAUDE.md](CLAUDE.md): このリポジトリで作業するときの方針

## ライセンス

MIT
