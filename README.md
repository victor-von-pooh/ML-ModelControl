# ML-ModelControl

「機械学習を全て GUI 上で行う」アプリのうち, 「モデルの作成・選定」の段階を担うライブラリ. モデルの部品を登録簿として持ち, 部品をつないだ定義から PyTorch の `nn.Module` を組み立てる. この段階の画面のアプリは [ML-CreateArchitecture](https://github.com/victor-von-pooh/ML-CreateArchitecture).

## できること

- `nn.Linear` のような層, 足し算や連結のような演算, 外部のライブラリ (PyTorch Geometric, Hugging Face の transformers など) の層とモデルを, 同じ形の部品として扱う
- 部品をつないだ定義 (YAML か JSON) を確かめ, ノードごとに出力の形とパラメータ数を推定する
- 定義から `nn.Module` を組み立てる. 分岐と合流のあるモデルや, 学習済みのモデルの一部だけを学習する設定も定義に書ける
- 自作の部品を登録すると, 定義に書ける. 保存した定義は, 別の定義の中で部品 (部分モデル) として使える
- 電波や光のように大きさと位相の両方に意味があるデータを, 複素数 (complex64) のまま計算する部品 (`complex.Conv2d` など) と, 波を位相まで復元する例がある
- よくある形のモデルの定義を, 例として同梱する (CNN, Transformer, U-Net, VAE, 拡散モデルなど)
- 公開のモデルのどの層に知りたい情報が残っているかを測った後に, その層の特徴に頭 (全結合) を付けて学習する例を同梱する. 音声, 画像, 文の, 分類と回帰がある (`pretrained_layer_audio_classifier` など)
- 合う例が無い課題では, 受け取るものと出すものの形から, そのまま学習を始められる定義を書く (`default_spec`)
- 端と端がつながる (周期の境界の) 格子の課題では, 学習と違う細かさの格子も受け取れる定義を書く (`default_spec` の `periodic`)
- 近くの点だけを見る同じ規則で決まる課題 (セルオートマトンや, 差分で進む物理の計算など) では, 書いた数の点先までしか見ない定義を書く. 学習と違う大きさの格子にも, 同じ規則をそのまま使える (`default_spec` の `near`)
- 公開されている画像のモデル (DINOv2, ViT, ResNet など) から, 画像の位置ごとの特徴を, どのモデルでも同じ並びで取り出す. 値の範囲や大きさが合わない画像では止まる. `resize` を選ぶと, どの大きさの画像も自分で合わせて計算するので, 小さい画像をほかのモデルと一緒に使える (`hf.ImageFeatures`)
- 公開されている音のモデル (HuBERT, wav2vec 2.0, Whisper など) から, 音の刻みごとの特徴を取り出す. 波形をそのまま渡せる. サンプリング周波数や長さが合わない音では止まる (`hf.AudioFeatures`)
- 公開されている文のモデル (sentence-transformers のモデル, BERT など) から, 文 1 つにつき 1 つの数の並びを取り出す. 単語の平均や先頭の印といったまとめ方は, 配布元の設定に従う (`hf.TextFeatures`)
- 公開されている文, 画像, 音のモデルで, 最後の層だけでなく途中の層の出力も番号で選んで取り出す
- どの層に知りたい情報が残っているかを比べられるように, 公開のモデルを 1 回だけ計算して, 全ての層の 1 件ごとの特徴を取り出す (`layer_features`)
- 定義から組み立てたモデルでも, 重みを持つ部品ごとに, 1 件ごとの特徴を取り出す. 学習したモデルのどこまで情報が残っているかを調べられる (`model_layers`)
- 公開されている VAE (Stable Diffusion の VAE, TAESD など) で, 画像を小さな潜在表現に縮め, 学習した後に画像へ戻す. 値の範囲と潜在表現の大きさは部品の中でそろえる (`hf.LatentEncoder`, `hf.LatentDecoder`)
- 公開のモデルを使う定義を, 配布元に届かない PC でも組み立てられるように, 層の数や前処理の設定のファイルを定義の隣に写す (`save_hub_settings`). 学習した重みを全て後から読むなら, `build_model` に `pretrained=False` を渡すと, 配布元の重みを読まない (torchvision の部品を除く)
- 文献と同じ書き方の式 (`mean((G(x) - y)^2)` など) を読み, 渡した値とモデルで計算する. 微分, 途中の量, 繰り返しも式に書ける
- 学習したモデルを式でつないだ定義 (画像を縮めて戻す `G(E(image))` など) を, 1 つのモデルとして組み立てる
- 式の途中の値 (向きから計算した電波など) の所に, 測った値を渡して計算する. 学習で見た値の範囲を測り (`measure_seen`), 渡した値がその範囲の外かを見分ける (`compare_seen`)
- 部品をつないだ定義と同じ計算をする Python のコードを書き出す. 学習済みの重みのライセンスを配布元から読む

## どのアプリから使われるか

| 相手 | 使うこと |
| --- | --- |
| ML-CreateArchitecture | 部品の一覧を画面に出し, 組んだ定義を確かめて形を推定する |
| 学習のスクリプト (ML-Quest が書き出すテンプレート) | 定義からモデルを組み立てる |
| ML-Found | config に書いた式を計算する |
| ML-Inference, ML-Provide | 実験にコピーした定義から推論に使うモデルを組み立て, 学習済みの重みのライセンスを確かめる |
| ML-Dashboard | 列の予測の学習を始める前に, 定義の形がデータセットに合うかを確かめる |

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

引数と戻り値の細部は, 各関数の docstring にある.

### 学習のスクリプトで定義からモデルを組み立てる

学習のスクリプトでは, 定義のファイルから `build_model` でモデルを組み立てる. ML-Quest が書き出すテンプレートには, この部分が書いてある. 定義の場所は config の `model.spec` に書く (config の書き方は [ML-Found](https://github.com/victor-von-pooh/ML-Found) の README にある).

```python
# train.py (学習のプロジェクトのディレクトリに置く)
from pathlib import Path

from ml_found import load_project_config, start_experiment
from ml_modelcontrol import build_model, validate

PROJECT_DIR = Path(__file__).resolve().parent
cfg, diff = load_project_config(str(PROJECT_DIR))
spec = PROJECT_DIR / cfg.model.spec

# 実験の出力先を作る前に定義を確認 (読めない定義もエラーとして返る)
errors = [issue["message"] for issue in validate(spec)
          if issue["severity"] == "error"]
if errors:
    raise SystemExit("定義にエラーがあります\n" + "\n".join(errors))

# 実験にコピーした定義から組み立て (相対のパスの起点は元の定義の場所)
experiment = start_experiment(cfg, diff, str(PROJECT_DIR))
base_dir = None
if experiment.model_spec_path is not None:
    spec = experiment.model_spec_path
    base_dir = experiment.model_spec_source.parent
model = build_model(spec, seed=cfg.experiment.seed, base_dir=base_dir)
```

`start_experiment` は定義を実験にコピーし, コピーの場所を `model_spec_path` に, 元の定義の場所を `model_spec_source` に入れる. コピーできなかったとき (プロジェクトの外のファイルなど) は, どちらも `None` になるので, プロジェクトの定義から組み立てる. 組み立てたモデルは普通の `nn.Module` なので, ML-Found の `Trainer` にそのまま渡せる.

### 自作の部品を書いてアプリに読み込ませる

自作の部品は, モジュールに `nn.Module` のクラスを書き, リスト `UNITS` で宣言する. `__init__` の引数が部品の引数になり, `forward` の引数が入力ポートになる.

```python
# my_lab/units.py (Python が import できる場所に置く)
import torch
from torch import nn


class GatedBlock(nn.Module):
    def __init__(self, features: int):
        # 親クラスのコンストラクタを呼び出す
        super(GatedBlock, self).__init__()

        # 0 から 1 の間の重みを求める層の定義
        self.gate = nn.Sequential(nn.Linear(features, features), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 重みを掛けた入力
        y = x * self.gate(x)

        return y


# 部品の宣言 (クラスか, register_unit の引数の辞書のリスト)
UNITS = [
    {"cls": GatedBlock, "name": "my.Gated",
     "description": "入力に 0 から 1 の間の重みを掛けて通す部品",
     "notes": {"features": {"description": "入力の幅", "minimum": 1}}}
]
```

- `UNITS` の代わりに, 関数 `register_units(register)` の中で `register(GatedBlock, name="my.Gated")` のように登録してもよい
- 宣言に書ける引数 (`description`, `outputs`, `notes` など) の意味は, `register_unit` の docstring にある
- アプリで使うときは, モジュールの名前 (例では `my_lab.units`) をアプリの起動の設定に書く. ML-CreateArchitecture は読み込んだ部品を一覧に出す. 推論の段階 (ML-Provide) は, 定義からモデルを組み立てるために読み込むだけ
- 起動の設定の書き方は, ML-Studio から使うときは ML-Studio の docs/GUIDE.md に, アプリを単独で起動するときは各アプリの README にある
- 読み込んだときに中のコードがそのまま動くので, 起動の設定には信頼できるものだけを書く
- 学習のスクリプトのような Python のコードでは, `build_model` の前に `register_units_from(["my_lab.units"])` を呼ぶ

## 文書

- [CODING_STYLE.md](CODING_STYLE.md): コードの書き方
- [CLAUDE.md](CLAUDE.md): このリポジトリで作業するときの方針

## ライセンス

MIT
