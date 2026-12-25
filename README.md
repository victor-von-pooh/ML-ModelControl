# ML-ModelControl

「機械学習を全て GUI 上で行う」アプリのうち, 「モデルの作成・選定」の段階を担うライブラリ. モデルの部品を登録簿として持ち, 部品をつないだ定義から PyTorch の `nn.Module` を組み立てる. この段階の画面のアプリは [ML-CreateArchitecture](https://github.com/victor-von-pooh/ML-CreateArchitecture).

## できること

- `nn.Linear` のような層, 足し算や連結のような演算, 外部のライブラリ (PyTorch Geometric, Hugging Face の transformers など) の層とモデルを, 同じ形の部品として扱う
- 部品をつないだ定義 (YAML か JSON) を確かめ, ノードごとに出力の形とパラメータ数を推定する
- 定義から `nn.Module` を組み立てる. 分岐と合流のあるモデルや, 学習済みのモデルの一部だけを学習する設定も定義に書ける
- 自作の部品を登録すると, 定義に書ける. 保存した定義は, 別の定義の中で部品 (部分モデル) として使える
- よくある形のモデルの定義を, 例として同梱する (CNN, Transformer, U-Net, VAE, 拡散モデルなど)
- 定義と同じ計算をする Python のコードを書き出す. 学習済みの重みのライセンスを配布元から読む

## どのアプリから使われるか

| 相手 | 使うこと |
| --- | --- |
| ML-CreateArchitecture | 部品の一覧を画面に出し, 組んだ定義を確かめて形を推定する |
| 学習のスクリプト (ML-Quest が書き出す雛形) | 定義からモデルを組み立てる |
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

### 学習のスクリプトで定義からモデルを組み立てる

学習のスクリプトでは, 定義のファイルから `build_model` でモデルを組み立てる. ML-Quest が書き出す雛形には, この部分が書いてある. 定義のファイルは, 学習のプロジェクトの config の `model.spec` で指す (config の書き方は [ML-Found](https://github.com/victor-von-pooh/ML-Found) の README にある).

```python
# train.py (学習のプロジェクトのディレクトリに置く)
from pathlib import Path

from ml_found import load_project_config
from ml_modelcontrol import build_model, infer

PROJECT_DIR = Path(__file__).resolve().parent
cfg, diff = load_project_config(str(PROJECT_DIR))

# 定義から組み立て (引数の不足などのエラーは SpecError で止まる)
spec_path = PROJECT_DIR / cfg.model.spec
model = build_model(spec_path, seed=cfg.experiment.seed)

# 形のエラー (in_features の食い違いなど) は組み立てでは分からないので,
# 学習を始める前に形の推定で確かめる
shapes = infer(spec_path)
if not shapes["ok"]:
    errors = [
        f"{name}: {node['error']}"
        for name, node in shapes["nodes"].items() if node["status"] == "error"
    ]
    raise SystemExit("形を計算できません\n" + "\n".join(errors))
```

組み立てたモデルは普通の `nn.Module` なので, ML-Found の `Trainer` にそのまま渡せる.

### 自作の部品を書いてアプリに読み込ませる

自作の部品は, モジュールに `nn.Module` のクラスを書き, リスト `UNITS` で宣言する.

```python
# my_lab/units.py (Python が import できる場所に置く)
import torch
from torch import nn


class GatedBlock(nn.Module):
    def __init__(self, features: int):
        # 親クラスのコンストラクタを呼び出す
        super(GatedBlock, self).__init__()

        # 0 から 1 の重みを求める層の定義
        self.gate = nn.Sequential(nn.Linear(features, features), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 重みを掛けた入力
        y = x * self.gate(x)

        return y


# 部品の宣言 (クラスか, register_unit の引数の辞書のリスト)
UNITS = [
    {"cls": GatedBlock, "name": "my.Gated",
     "notes": {"features": {"description": "入力の幅", "minimum": 1}}}
]
```

`UNITS` の代わりに, 関数 `register_units(register)` の中で `register(GatedBlock, name="my.Gated")` のように登録してもよい. モジュールの名前 (例では `my_lab.units`) をアプリの起動の設定に書くと, アプリは起動のときにそのモジュールを読み込み, 部品の一覧に出す. 設定の書き方は, ML-Studio から使うときは ML-Studio の docs/GUIDE.md に, アプリを単独で起動するときは各アプリの README にある. 学習のスクリプトのような Python のコードでは, `build_model` の前に `register_units_from(["my_lab.units"])` を呼ぶ. 読み込んだモジュールは任意のコードとして動くので, 信頼できるものだけを書く. 宣言に書ける引数 (`outputs`, `notes` など) の意味は, `register_unit` の docstring にある.

引数と戻り値の細部は, 各関数の docstring にある.

## 文書

- [CODING_STYLE.md](CODING_STYLE.md): コードの書き方
- [CLAUDE.md](CLAUDE.md): このリポジトリで作業するときの方針

## ライセンス

MIT
