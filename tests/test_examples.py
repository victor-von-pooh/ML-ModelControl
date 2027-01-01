import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from ml_modelcontrol import (
    adapt_example, array_values, build_model, infer, list_examples,
    load_example, pretrained_info, validate
)
from ml_modelcontrol.infer import example_input


def skip_missing(units: set[str]) -> None:
    """
    例の部品が使うライブラリが無ければ, テストを飛ばす関数

    Parameters
    ----------
    units: set[str]
        例のノードの部品の名前

    Returns
    ----------
    None
    """
    # PyTorch Geometric と torchvision は任意の依存
    if any(unit.startswith("pyg.") for unit in units) and (
        importlib.util.find_spec("torch_geometric") is None
    ):
        pytest.skip("PyTorch Geometric が入っていません")
    if any(unit.startswith("tv.") for unit in units) and (
        importlib.util.find_spec("torchvision") is None
    ):
        pytest.skip("torchvision が入っていません")


@pytest.mark.parametrize(
    "name", [example["name"] for example in list_examples()]
)
def test_example(name: str) -> None:
    """
    同梱した例のモデルの定義が, 確かめてエラーが無く, 形を推定できることを
    確かめる関数

    Parameters
    ----------
    name: str
        例の名前

    Returns
    ----------
    None
    """
    # 使うライブラリが無い例は飛ばし, Hugging Face の例は確認だけ (形の推定
    # ではモデルの設定を取得するのでネットワークが要る)
    spec = load_example(name)
    units = {node["unit"] for node in spec["nodes"].values()}
    skip_missing(units)
    if any(unit.startswith("hf.") for unit in units):
        if importlib.util.find_spec("transformers") is None:
            pytest.skip("transformers が入っていません")
        errors = [
            issue for issue in validate(spec) if issue["severity"] == "error"
        ]
        assert errors == []
        return
    assert validate(spec) == []
    result = infer(spec)
    assert result["ok"], result
    assert spec["description"]


def test_example_names() -> None:
    """
    例の一覧と, 一覧に無い名前の読み込みを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 一覧に名前と説明, 無い名前やパスは読めない
    names = {example["name"] for example in list_examples()}
    assert {
        "mlp", "cnn_classifier", "gcn_graph_classifier",
        "unet_segmentation", "point_cloud_predictor",
        "point_cloud_classifier", "denoise_audio",
        "field_to_field_2d", "field_to_field_1d",
        "field_to_value_2d", "field_to_value_1d",
        "wave_to_wave_2d", "wave_to_wave_1d"
    } <= names
    with pytest.raises(KeyError):
        load_example("../pyproject")


# 役割ごとのテンプレートの例 (生成, 表現の学習, 推薦, 強化学習, 異常の検知,
# 効果の見積もり, 価格の最適化, 需要の予測と発注)
ROLE_TEMPLATES = [
    "vae", "gan_generator", "gan_discriminator", "diffusion_denoiser",
    "conditional_diffusion_denoiser", "contrastive_encoder",
    "two_tower_retrieval", "policy_value", "tabular_autoencoder",
    "tabular_uplift", "tabular_uplift_s", "tabular_price", "tabular_demand"
]

# テンプレートの出力の名前ごとの形 (入力の例のバッチは 8)
ROLE_SHAPES = {
    "vae": {"recon": [8, 16], "mu": [8, 8], "logvar": [8, 8]},
    "gan_generator": {"fake": [8, 24]},
    "gan_discriminator": {"logit": [8, 1]},
    "diffusion_denoiser": {"noise": [8, 16]},
    "conditional_diffusion_denoiser": {"noise": [8, 16]},
    "contrastive_encoder": {"embedding": [8, 16], "similarity": [8, 8]},
    "two_tower_retrieval": {
        "score": [8, 8], "user_embedding": [8, 16],
        "item_embedding": [8, 16]
    },
    "policy_value": {"logits": [8, 4], "value": [8, 1]},
    "tabular_autoencoder": {"recon": [8, 16]},
    "tabular_uplift": {"treated": [8, 1], "control": [8, 1]},
    "tabular_uplift_s": {"outcome": [8, 1]},
    "tabular_price": {"units": [8, 1]},
    "tabular_demand": {"quantiles": [8, 9]}
}


def random_input(spec: dict) -> dict[str, torch.Tensor]:
    """
    入力の例の小数の値を, 決まった種の乱数に置き換えた値を作る関数

    0 だけの入力では全結合の層が偏りしか返さず, 書き出したコードとの
    食い違いを見逃すため

    Parameters
    ----------
    spec: dict
        モデルの定義

    Returns
    ----------
    values: dict[str, torch.Tensor]
        入力の名前ごとの値 (整数と真偽値の入力は例のまま)
    """
    # 小数の入力だけを乱数に置き換え
    generator = torch.Generator().manual_seed(0)
    values = example_input(spec)
    for name, value in values.items():
        if value.is_floating_point():
            values[name] = torch.randn(value.shape, generator=generator)

    return values


def assert_same_output(expected: object, actual: object) -> None:
    """
    組み立てたモデルと書き出したコードの出力が同じことを確かめる関数

    Parameters
    ----------
    expected: object
        組み立てたモデルの出力 (テンソルか, 出力の名前をキーにした辞書)
    actual: object
        書き出したコードのモデルの出力

    Returns
    ----------
    None
    """
    # 出力が 2 つ以上の場合は名前ごとに比較
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert expected.keys() == actual.keys()
        for key in expected:
            assert torch.allclose(expected[key], actual[key]), key
    else:
        assert torch.allclose(expected, actual)


@pytest.mark.parametrize(
    "name", [example["name"] for example in list_examples()]
)
def test_example_build_and_export(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    同梱した例が組み立てられ, 書き出したコードがこのライブラリを読み込め
    なくても同じ計算をすることを確かめる関数 (演算のクラスを書き写すこと)

    Parameters
    ----------
    name: str
        例の名前
    monkeypatch: pytest.MonkeyPatch
        読み込めないライブラリを作るための差し替え

    Returns
    ----------
    None
    """
    from ml_modelcontrol import build_model, export_python

    # 使うライブラリが無い例と, Hugging Face の例 (組み立てにネットワークが
    # 要る) は飛ばし
    spec = load_example(name)
    units = {node["unit"] for node in spec["nodes"].values()}
    skip_missing(units)
    if any(unit.startswith("hf.") for unit in units):
        pytest.skip("Hugging Face の例は組み立てにネットワークを使います")

    # 書き出したコードがこのライブラリを読み込まないこと
    code = export_python(spec)
    assert "from ml_modelcontrol" not in code
    assert "import ml_modelcontrol" not in code

    # 学習済みの重みを読む例は, 組み立てにネットワークが要るので書き出しまで
    # (部分モデル (sub.) は登録簿に無く, 引数では重みを読まない)
    if any(
        pretrained_info(node["unit"], node.get("params"), fetch=False)
        for node in spec["nodes"].values()
        if not node["unit"].startswith("sub.")
    ):
        pytest.skip("学習済みの重みを読む例は組み立てにネットワークを使います")

    model = build_model(spec, seed=0).eval()

    # このライブラリを読み込めない状態で書き出したコードを実行
    namespace: dict = {}
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "ml_modelcontrol", None)
        exec(code, namespace)
    exported = namespace["Model"]().eval()
    exported.load_state_dict(model.state_dict())
    inputs = random_input(spec)
    with torch.no_grad():
        expected = model(**inputs)
        actual = exported(**inputs)
    assert_same_output(expected, actual)


@pytest.mark.parametrize(
    ("name", "output", "width"),
    [
        ("pretrained_image_classifier", "logits", 10),
        ("pretrained_image_regressor", "value", 1),
    ],
)
def test_pretrained_image_examples(
    name: str, output: str, width: int
) -> None:
    """
    学習済みの重みの画像の例 (分類と回帰) が, 学習済みの重みを読むノードを持ち, 頭が
    学習済みのモデルの出力の幅を読むことを確かめる関数

    学習のスクリプト (ML-Quest のテンプレート) は, 部品の引数で学習済みの重みを読む
    ノードを学習済みの重みとみなし, 作り方に合わせて止めるため

    Parameters
    ----------
    name: str
        例の名前
    output: str
        出力の名前
    width: int
        出力の最後の次元の大きさ (クラス数か, 回帰なら 1)

    Returns
    ----------
    None
    """
    # 重みを読むのは backbone だけ (ネットワークを使わずに判定)
    spec = load_example(name)
    found = [
        node_name for node_name, node in spec["nodes"].items()
        if pretrained_info(node["unit"], node.get("params"), fetch=False)
    ]
    assert found == ["backbone"]
    assert spec["outputs"] == {output: "head"}

    # 頭の in_features は学習済みのモデルの出力の幅 (torchvision が無ければ
    # 形の推定を飛ばす)
    if importlib.util.find_spec("torchvision") is None:
        pytest.skip("torchvision が入っていません")
    result = infer(spec)
    assert result["ok"], result
    backbone = result["nodes"]["backbone"]["outputs"]["out"]["shape"][-1]
    assert backbone == spec["nodes"]["head"]["params"]["in_features"]
    batch = spec["inputs"]["image"]["shape"][0]
    assert result["outputs"][output]["shape"] == [batch, width]


def save_tiny_image_model(path: Path, kind: str, size: int) -> int:
    """
    小さな画像のモデルの本体を手元に保存する関数

    Parameters
    ----------
    path: Path
        保存するディレクトリ
    kind: str
        vit (系列を出す) か resnet (高さと幅のある特徴を出す)
    size: int
        画像の高さと幅

    Returns
    ----------
    width: int
        モデルが出す特徴の幅 (隠れ層かチャンネルの大きさ)
    """
    # 重みは乱数 (ネットワークを使わない)
    transformers = pytest.importorskip("transformers")
    if kind == "vit":
        width = 16
        config = transformers.ViTConfig(
            hidden_size=width, num_hidden_layers=2, num_attention_heads=2,
            intermediate_size=32, image_size=size, patch_size=8
        )
    else:
        width = 24
        config = transformers.ResNetConfig(
            embedding_size=8, hidden_sizes=[8, width], depths=[1, 1],
            layer_type="basic"
        )
    transformers.AutoModel.from_config(config).save_pretrained(path)

    return width


@pytest.mark.parametrize("kind", ["vit", "resnet"])
@pytest.mark.parametrize(
    ("name", "output", "width"),
    [("hf_image_classifier", "logits", 10),
     ("hf_image_regressor", "value", 1)],
)
def test_hf_image_examples(
    tmp_path: Path, name: str, output: str, width: int, kind: str
) -> None:
    """
    画像の前処理器と同じモデルの本体を読む例 (分類と回帰) が, ML-EDA が
    書き出す pixel_values を受け取り, 学習済みの重みを読むノードの外に頭を持ち,
    出力の形の違うモデル (ViT と ResNet) に替えても同じつなぎ方で通ることを
    確かめる関数

    頭だけ学習する作り方 (ML-Quest のテンプレート) は, 学習済みの重みを読むノードを
    全て止めるので, 頭が外に無いと学習するものが残らないため

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    name: str
        例の名前
    output: str
        出力の名前
    width: int
        出力の最後の次元の大きさ (クラス数か, 回帰なら 1)
    kind: str
        モデルの種類 (save_tiny_image_model の kind)

    Returns
    ----------
    None
    """
    # 重みを読むのは backbone だけ (ネットワークを使わずに判定)
    spec = load_example(name)
    found = [
        node_name for node_name, node in spec["nodes"].items()
        if pretrained_info(node["unit"], node.get("params"), fetch=False)
    ]
    assert found == ["backbone"]
    assert list(spec["inputs"]) == ["pixel_values"]
    assert spec["outputs"] == {output: "head"}

    # 重みが配られていないことがある pooler_output を避けた接続
    assert spec["nodes"]["pool"]["inputs"] == "backbone:last_hidden_state"
    norm = spec["nodes"]["norm"]["params"]
    head = spec["nodes"]["head"]["params"]
    assert norm["num_features"] == head["in_features"] == 768

    # モデルの名前だけを替えたときの, 幅が合わないことと直す値の文
    hidden = save_tiny_image_model(tmp_path, kind, 32)
    spec["nodes"]["backbone"]["params"] = {
        "model_name": str(tmp_path), "local_files_only": True
    }
    spec["inputs"]["pixel_values"]["shape"] = [2, 3, 32, 32]
    result = infer(spec)
    assert not result["ok"]
    assert f"num_features を {hidden} に" in result["nodes"]["norm"]["error"]

    # 幅を合わせた定義の形の推定と組み立て (出力は 1 件に 1 組の値)
    norm["num_features"] = head["in_features"] = hidden
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"][output]["shape"] == [2, width]
    model = build_model(spec, seed=0).eval()
    with torch.no_grad():
        values = model(pixel_values=torch.randn(2, 3, 32, 32))
    assert values.shape == (2, width)


def test_hf_image_example_without_features(tmp_path: Path) -> None:
    """
    画像の前処理器と同じモデルを読む例のモデルを, last_hidden_state を
    出さないもの (MaskFormer) に替えると, 使えない理由の文で止まることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 設定だけの保存 (形の推定は重みを読まない)
    transformers = pytest.importorskip("transformers")
    transformers.MaskFormerConfig().save_pretrained(tmp_path)
    spec = load_example("hf_image_classifier")
    spec["nodes"]["backbone"]["params"] = {
        "model_name": str(tmp_path), "local_files_only": True
    }
    result = infer(spec)
    assert not result["ok"]
    assert "last_hidden_state を出さない" in result["nodes"]["pool"]["error"]


def test_role_templates() -> None:
    """
    役割ごとのテンプレートの例が一覧にあり, 説明に学習の step で行うことを
    書いていることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 一覧の名前と説明
    descriptions = {
        example["name"]: example["description"]
        for example in list_examples()
    }
    assert set(ROLE_SHAPES) == set(ROLE_TEMPLATES)
    for name in ROLE_TEMPLATES:
        assert name in descriptions
        assert "学習の step" in descriptions[name], name

    # 推定した出力の名前と形 (loss に使う値と, 類似度の表の形)
    for name, shapes in ROLE_SHAPES.items():
        result = infer(load_example(name))
        found = {
            key: output["shape"] for key, output in result["outputs"].items()
        }
        assert found == shapes, name


def test_conditional_diffusion_denoiser() -> None:
    """
    条件付きの拡散のテンプレートが, 条件のベクトルと 0 のベクトル (条件なし) の
    どちらでも予測したノイズを x と同じ形で返し, 条件で予測が変わることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_modelcontrol import build_model

    # 条件の次元を変えた定義を組み立てて, 1 回の順伝播
    spec = adapt_example(
        "conditional_diffusion_denoiser", {"features": 12, "condition": 5}
    )
    assert list(spec["inputs"]) == ["x", "t", "cond"]
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["noise"]["shape"] == [8, 12]
    model = build_model(spec, seed=0).eval()
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(4, 12, generator=generator)
    t = torch.arange(4)
    cond = torch.randn(4, 5, generator=generator)
    with torch.no_grad():
        conditioned = model(x=x, t=t, cond=cond)
        unconditioned = model(x=x, t=t, cond=torch.zeros(4, 5))
    assert conditioned.shape == x.shape
    assert unconditioned.shape == x.shape

    # 条件のある予測と条件なしの予測は違う (guidance で混ぜる 2 つ)
    assert not torch.allclose(conditioned, unconditioned)


def test_vae_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    VAE の例が, 学習の形では乱数を引き, 評価の形では平均を使うことと,
    書き出したコードも同じ種で同じ値を引くことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        読み込めないライブラリを作るための差し替え

    Returns
    ----------
    None
    """
    from ml_modelcontrol import build_model, export_python

    # 組み立てたモデルと, このライブラリを読み込めない状態で書き出したコード
    spec = load_example("vae")
    model = build_model(spec, seed=0)
    code = export_python(spec)
    namespace: dict = {}
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "ml_modelcontrol", None)
        exec(code, namespace)
    exported = namespace["Model"]()
    exported.load_state_dict(model.state_dict())
    inputs = random_input(spec)

    # 学習の形の同じ種での一致と, 評価の形 (平均のまま) との違い
    with torch.no_grad():
        torch.manual_seed(1)
        sampled = model(**inputs)
        torch.manual_seed(1)
        assert_same_output(sampled, exported(**inputs))
        mean = model.eval()(**inputs)
    assert not torch.allclose(sampled["recon"], mean["recon"])
    assert torch.allclose(sampled["mu"], mean["mu"])


def test_standalone_export() -> None:
    """
    書き出すコードの読み込みの行を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_modelcontrol import export_python

    # standalone=False は今までどおり読み込む
    assert "from ml_modelcontrol import ops" in export_python(
        load_example("residual_mlp"), standalone=False
    )

    # 書き写したクラスが使う名前だけを読み込む (使わない Any を読み込まない)
    code = export_python(load_example("mlp"))
    assert "import torch\n" not in code and "from typing" not in code
    code = export_python(load_example("residual_mlp"))
    assert "from typing" not in code


def test_standalone_export_conflicts(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書き写すクラスの名前の重なりと, 中身を読めない場合の扱いを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        中身を読めない状態を作るための差し替え

    Returns
    ----------
    None
    """
    import inspect

    from torch import nn

    from ml_modelcontrol import export_python, register_unit

    # 自作の部品のクラスと書き写す演算のクラスの名前が同じ場合はエラー
    class Add(nn.Module):
        def forward(self, x):
            return x

    Add.__module__ = "mypkg"
    register_unit(Add, name="test_export.Add")
    spec = {
        "inputs": {"x": {"shape": [2, 3]}},
        "nodes": {
            "d": {"unit": "test_export.Add", "inputs": "x"},
            "s": {"unit": "op.Add", "inputs": {"xs": ["x", "d"]}}
        },
        "outputs": {"y": "s"}
    }
    with pytest.raises(ValueError, match="Add"):
        export_python(spec)

    # 書き写したクラスが使う名前はクラスの名前に使えない
    with pytest.raises(ValueError, match="torch"):
        export_python(load_example("residual_mlp"), class_name="torch")

    # 中身を読めない環境では, 注意を出して読み込む行を残す
    def broken(value: object) -> str:
        raise OSError("no source")

    monkeypatch.setattr(inspect, "getsource", broken)
    with pytest.warns(UserWarning, match="読めない"):
        code = export_python(load_example("residual_mlp"))
    assert "from ml_modelcontrol import ops" in code


def test_merge_imports() -> None:
    """
    同じモジュールから読み込む行を 1 行にまとめることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_modelcontrol.export import merge_imports

    assert merge_imports([
        "import torch", "", "from torch import nn",
        "from torch_geometric.nn import GCNConv",
        "from torch_geometric.nn import MeanAggregation",
        "from torch_geometric.nn import GCNConv"
    ]) == [
        "import torch", "", "from torch import nn",
        "from torch_geometric.nn import GCNConv, MeanAggregation"
    ]


def test_segmentation_example() -> None:
    """
    U-Net の例が, 問題の設定の骨組みの仮のモデルと同じく (バッチ,
    チャンネル, 高さ, 幅) の画像から同じ高さと幅のクラスのスコアを出す
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_modelcontrol import build_model

    # 例の形と, 例と違う 4 の倍数の高さと幅のどちらでも同じ大きさで返す
    spec = load_example("unet_segmentation")
    result = infer(spec)
    assert result["outputs"]["logits"]["shape"] == [4, 2, 32, 32]
    model = build_model(spec, seed=0).eval()
    with torch.no_grad():
        logits = model(torch.rand(2, 3, 48, 64))
    assert logits.shape == (2, 2, 48, 64)

    # 骨組みと同じ画素ごとの交差エントロピーでの学習 (入力の最初の層まで
    # 届く勾配)
    model.train()
    labels = torch.randint(0, 2, (2, 16, 16))
    loss = torch.nn.CrossEntropyLoss()(
        model(torch.rand(2, 3, 16, 16)), labels
    )
    loss.backward()
    assert model.nodes["enc1a"].weight.grad is not None


def test_point_cloud_example() -> None:
    """
    点群の例が, 問題の設定の骨組みの仮のモデルと同じく (バッチ, 入力の
    点の数, 3) から (バッチ, 出す点の数, 3) を出し, 入力の点の数と並びに
    依らないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_modelcontrol import build_model

    # 例の形と, 例と違う入力の点の数
    spec = load_example("point_cloud_predictor")
    result = infer(spec)
    assert result["outputs"]["cloud"]["shape"] == [4, 256, 3]
    model = build_model(spec, seed=0).eval()
    points = torch.randn(2, 1000, 3)
    with torch.no_grad():
        cloud = model(points)
        shuffled = model(points[:, torch.randperm(1000)])
    assert cloud.shape == (2, 256, 3)
    assert torch.allclose(cloud, shuffled, atol=1e-6)

    # 骨組みと同じ Chamfer 距離での学習 (最初の層まで届く勾配)
    model.train()
    target = torch.randn(2, 300, 3)
    pairs = torch.cdist(model(points), target) ** 2
    loss = (pairs.min(dim=2).values.mean() + pairs.min(dim=1).values.mean())
    loss.backward()
    assert model.nodes["encode1"].weight.grad is not None


def test_point_cloud_classifier_example() -> None:
    """
    点群の分類の例が, (バッチ, 点の数, 3) から (バッチ, クラス数) の
    スコアを出し, 点の数と並びに依らず, 交差エントロピーで学習できることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_modelcontrol import build_model

    # 例の形と, 例と違う点の数
    spec = load_example("point_cloud_classifier")
    result = infer(spec)
    assert result["outputs"]["logits"]["shape"] == [4, 10]
    model = build_model(spec, seed=0).eval()
    points = torch.randn(2, 500, 3)
    with torch.no_grad():
        logits = model(points)
        shuffled = model(points[:, torch.randperm(500)])
    assert logits.shape == (2, 10)
    assert torch.allclose(logits, shuffled, atol=1e-6)

    # 学習のスクリプトと同じ交差エントロピーで, 小さな点群を覚えられる
    torch.manual_seed(0)
    model.train()
    clouds = torch.randn(8, 64, 3)
    clouds[4:] *= 3.0
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    ce = nn.CrossEntropyLoss()
    for _ in range(30):
        optimizer.zero_grad()
        loss = ce(model(clouds), labels)
        loss.backward()
        optimizer.step()
    assert (model(clouds).argmax(dim=1) == labels).all()


def test_denoise_audio_example() -> None:
    """
    雑音の除去の例が, (バッチ, チャンネル, 標本の数) の波形から同じ形の
    波形を出し, 入力をそのまま通す道を持ち, 正解の波形との L1 で学習して
    入力をそのまま返すモデルより正解に近づくことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 例の形と, 例と違う長さ (畳み込みは長さを変えない)
    spec = load_example("denoise_audio")
    assert list(spec["inputs"]) == ["x"]
    assert spec["outputs"] == {"denoised": "add"}
    assert spec["nodes"]["add"]["inputs"] == {"xs": ["x", "head"]}
    result = infer(spec)
    assert result["outputs"]["denoised"]["shape"] == [2, 1, 16000]
    model = build_model(spec, seed=0).eval()
    for length in (16000, 12345):
        noisy = torch.randn(3, 1, length)
        with torch.no_grad():
            denoised = model(noisy)
            passed = model.compute(
                {"x": noisy, "head": torch.zeros_like(noisy)}
            )["denoised"]
        assert denoised.shape == (3, 1, length)
        # 推定した差分が 0 なら入力をそのまま返す (入力を通す道)
        assert torch.equal(passed, noisy)

    # 学習のスクリプトと同じ波形の L1 で, 正弦波に足した雑音を減らせる
    torch.manual_seed(0)
    model.train()
    steps = torch.arange(2000) / 16000
    clean = 0.5 * torch.sin(
        2 * torch.pi * torch.tensor([[220.0], [330.0], [440.0], [550.0]])
        * steps
    ).unsqueeze(1)
    noisy = clean + 0.2 * torch.randn_like(clean)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(100):
        optimizer.zero_grad()
        loss = (model(noisy) - clean).abs().mean()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        error = (model(noisy) - clean).abs().mean()
    assert error < 0.5 * (noisy - clean).abs().mean()


def smoothing_pair(
    axes: int, size: int, count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    熱が広がる計算の, 初めの温度と後の温度の組を作る関数

    端で熱の出入りが無い余弦の和を初めの場とし, 細かい波ほど強く弱めた場を
    後の場とする

    Parameters
    ----------
    axes: int
        空間の軸の数 (1 か 2)
    size: int
        軸ごとの大きさ
    count: int
        件数

    Returns
    ----------
    fields: tuple[torch.Tensor, torch.Tensor]
        初めの場と後の場 (件数, 1, 空間...)
    """
    # 軸ごとの波 (波の数 1 から 4) と, 軸の組み合わせごとの乱数の強さ
    generator = torch.Generator().manual_seed(0)
    waves = torch.arange(1, 5)
    points = (torch.arange(size) + 0.5) / size
    basis = torch.cos(torch.pi * waves.unsqueeze(1) * points)
    decay = torch.exp(-0.15 * waves ** 2)
    if axes == 1:
        power = torch.randn(count, 4, generator=generator) / waves
        first = torch.einsum("na,ax->nx", power, basis)
        later = torch.einsum("na,ax->nx", power * decay, basis)
    else:
        power = torch.randn(count, 4, 4, generator=generator)
        power = power / waves / waves.unsqueeze(1)
        fade = decay * decay.unsqueeze(1)
        first = torch.einsum("nab,ax,by->nxy", power, basis, basis)
        later = torch.einsum("nab,ax,by->nxy", power * fade, basis, basis)
    fields = (first.unsqueeze(1), later.unsqueeze(1))

    return fields


@pytest.mark.parametrize(
    "name, axes", [("field_to_field_2d", 2), ("field_to_field_1d", 1)]
)
def test_field_to_field_examples(name: str, axes: int) -> None:
    """
    配列から配列を出す例が, 入力を補間して足す道を持ち, 熱が広がる計算を
    学習して, 学習に使わない件で入力をそのまま返すモデルと学習用の平均を
    返すモデルより正解に近づくことを確かめる関数

    Parameters
    ----------
    name: str
        例の名前
    axes: int
        空間の軸の数

    Returns
    ----------
    None
    """
    # 入力と出力の名前と, 入力を足す道
    size = 16 if axes == 2 else 64
    shape = (1, *[size] * axes)
    spec = adapt_example(name, array_values(name, shape, shape))
    assert list(spec["inputs"]) == ["x"]
    assert spec["outputs"] == {"y": "add"}
    model = build_model(spec, seed=0)
    first, later = smoothing_pair(axes, size, 72)
    with torch.no_grad():
        passed = model.compute(
            {"x": first, "head": torch.zeros_like(first)}
        )["y"]
        assert torch.allclose(passed, model.nodes["skip"](first), atol=1e-6)

    # 学習のスクリプトと同じ MSE での学習 (後ろの 8 件は使わない)
    torch.manual_seed(0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    mse = nn.MSELoss()
    for _ in range(30):
        for index in torch.randperm(64).split(16):
            optimizer.zero_grad()
            loss = mse(model(first[index]), later[index])
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        error = mse(model(first[64:]), later[64:])
        average = later[:64].mean(dim=0, keepdim=True).expand_as(later[64:])
        assert error < 0.25 * mse(first[64:], later[64:])
        assert error < 0.25 * mse(average, later[64:])


@pytest.mark.parametrize("name, small, enough", [
    ("field_to_field_2d", (15, 32), (16, 16)),
    ("field_to_field_1d", (63,), (64,)),
])
def test_field_to_field_circular(
    name: str, small: tuple, enough: tuple
) -> None:
    """
    配列から配列を出す例の padding_mode を circular に替えたモデルが, 説明に
    書いた大きさから動き, それより小さいと動かないことを確かめる関数

    Parameters
    ----------
    name: str
        例の名前
    small: tuple
        小さすぎる空間の大きさ
    enough: tuple
        説明に書いた一番小さい空間の大きさ

    Returns
    ----------
    None
    """
    assert f"{enough[0]} 以上のとき" in load_example(name)["description"]
    for space, works in ((enough, True), (small, False)):
        shape = (1, *space)
        spec = adapt_example(name, array_values(name, shape, shape))
        for node in spec["nodes"].values():
            if "padding_mode" in node.get("params", {}):
                node["params"]["padding_mode"] = "circular"
        model = build_model(spec, seed=0)
        with torch.no_grad():
            if works:
                assert model(torch.zeros(1, *shape)).shape == (1, *shape)
                continue
            with pytest.raises(RuntimeError, match="wrapping"):
                model(torch.zeros(1, *shape))


def train_single(
    model: nn.Module, inputs: torch.Tensor, answers: torch.Tensor,
    loss: nn.Module
) -> torch.Tensor:
    """
    1 件に 1 つの値やクラスを出すモデルを学習し, 残した件の出力を返す関数

    Parameters
    ----------
    model: nn.Module
        学習するモデル
    inputs: torch.Tensor
        入力の配列 (後ろの 32 件は学習に使わない)
    answers: torch.Tensor
        正解 (値は (件数, 1), クラスは番号)
    loss: nn.Module
        学習に使う loss

    Returns
    ----------
    outputs: torch.Tensor
        学習に使わない 32 件の出力
    """
    # 小さいバッチで 20 エポック
    torch.manual_seed(0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(20):
        for index in torch.randperm(len(inputs) - 32).split(16):
            optimizer.zero_grad()
            loss(model(inputs[index]), answers[index]).backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        outputs = model(inputs[-32:])

    return outputs


def test_field_to_value_example() -> None:
    """
    2 次元の場から値を出す例が, 山の位置と高さで決まる値を学習し, 学習に使わ
    ない件で, 学習用の平均を返すモデルより正解に近づくことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 2 チャンネルの場. 値は, 1 つ目の山の横の位置と 2 つ目の山の高さの和
    generator = torch.Generator().manual_seed(0)
    place, height = torch.rand(2, 160, generator=generator)
    points = (torch.arange(16) + 0.5) / 16
    rows = torch.exp(-((points - 0.5) ** 2) / 0.02)
    moved = torch.exp(-((points - place[:, None]) ** 2) / 0.02)
    fixed = height[:, None] * rows
    x = torch.stack([
        torch.einsum("a,nb->nab", rows, moved),
        torch.einsum("a,nb->nab", rows, fixed)
    ], dim=1)
    y = (place + height).unsqueeze(1)
    y = (y - y[:-32].mean()) / y[:-32].std()
    name = "field_to_value_2d"
    spec = adapt_example(name, array_values(name, x.shape[1:], outputs=1))
    assert list(spec["inputs"]) == ["x"] and list(spec["outputs"]) == ["y"]

    # 標準化した正解なので, 平均を返すモデルの出力は 0
    mse = nn.MSELoss()
    found = train_single(build_model(spec, seed=0), x, y, mse)
    assert mse(found, y[-32:]) < 0.1 * mse(torch.zeros_like(found), y[-32:])


def test_wave_to_class_example() -> None:
    """
    1 次元の波形からクラスを出す例が, 波の細かさの違う 3 つのクラスを学習し,
    学習に使わない件を見分けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 3 チャンネルの波形. クラスごとに波の数が違い, 位相は件ごとに違う
    generator = torch.Generator().manual_seed(0)
    labels = torch.arange(160) % 3
    phase = 2 * torch.pi * torch.rand(160, 3, 1, generator=generator)
    waves = torch.tensor([4.0, 8.0, 16.0])[labels].reshape(160, 1, 1)
    points = 2 * torch.pi * torch.arange(128) / 128
    x = torch.sin(waves * points + phase)
    x = x + 0.3 * torch.randn(x.shape, generator=generator)
    name = "field_to_value_1d"
    spec = adapt_example(name, array_values(name, x.shape[1:], outputs=3))
    found = train_single(
        build_model(spec, seed=0), x, labels, nn.CrossEntropyLoss()
    )
    assert (found.argmax(dim=1) == labels[-32:]).float().mean() > 0.9


def test_wave_example_width() -> None:
    """
    1 次元の例の 1 か所の特徴に使う点の数が, 説明に書いた数と合うことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 真ん中の特徴 1 つの勾配が 0 でない入力の点の範囲. 最大値を取る層は
    # 選んだ点にしか勾配を流さないので, 件を多くして重ねる
    spec = load_example("field_to_value_1d")
    spec["outputs"] = {"y": "act3"}
    torch.manual_seed(0)
    x = torch.randn(256, 1, 256, requires_grad=True)
    build_model(spec, seed=0)(x)[:, :, 32].sum().backward()
    used = x.grad.abs().sum(dim=(0, 1)).nonzero().flatten()
    width = int(used.max() - used.min()) + 1
    assert f"まわり {width} 点まで" in spec["description"]


def test_tabular_autoencoder_example() -> None:
    """
    表の行の自己符号化器の例が, 入力と同じ幅の再構成を出し, 再構成の
    誤差から行ごとの異常の度合いを出せることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_modelcontrol import build_model

    # 例の形と, 例と違う行の数で入力と同じ形の再構成
    spec = load_example("tabular_autoencoder")
    result = infer(spec)
    assert result["outputs"]["recon"]["shape"] == [8, 16]
    model = build_model(spec, seed=0).eval()
    rows = torch.randn(5, 16)
    with torch.no_grad():
        recon = model(rows)
    assert recon.shape == rows.shape

    # 行ごとの異常の度合い (特徴の次元で平均した二乗誤差)
    scores = ((recon - rows) ** 2).mean(dim=1)
    assert scores.shape == (5,)
    assert bool(torch.isfinite(scores).all())

    # 再構成の二乗誤差での学習 (最初の層まで届く勾配)
    model.train()
    loss = nn.MSELoss()(model(rows), rows)
    loss.backward()
    assert model.nodes["enc1"].weight.grad is not None


def test_tabular_uplift_example() -> None:
    """
    表の行の効果の例が, 処置したときとしないときの 2 つの予測を (バッチ, 1)
    で出し, 処置の値で片方だけに付けた loss がその枝だけに届くことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_modelcontrol import build_model

    # 例の形と, 例と違う行の数で 2 つの出力
    spec = load_example("tabular_uplift")
    result = infer(spec)
    assert result["outputs"]["treated"]["shape"] == [8, 1]
    assert result["outputs"]["control"]["shape"] == [8, 1]
    model = build_model(spec, seed=0).eval()
    rows = torch.randn(6, 16)
    with torch.no_grad():
        outputs = model(rows)
    assert outputs["treated"].shape == (6, 1)
    assert outputs["control"].shape == (6, 1)

    # 行ごとの効果 (0 と 1 の結果は確率の差)
    effect = (
        torch.sigmoid(outputs["treated"]) - torch.sigmoid(outputs["control"])
    ).squeeze(1)
    assert effect.shape == (6,)
    assert bool((effect.abs() <= 1).all())

    # 処置の群の行だけの loss による勾配の範囲
    model.train()
    treatment = torch.tensor([1, 0, 1, 0, 1, 0])
    labels = torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0, 0.0])
    criterion = nn.BCEWithLogitsLoss()
    treated = treatment == 1
    loss = criterion(
        model(rows)["treated"].squeeze(1)[treated], labels[treated]
    )
    loss.backward()
    assert model.nodes["treated1"].weight.grad is not None
    assert model.nodes["control1"].weight.grad is None

    # 両方の群の loss の和での学習 (両方の枝の最初の層まで届く勾配)
    model.zero_grad(set_to_none=True)
    outputs = model(rows)
    loss = criterion(
        outputs["treated"].squeeze(1)[treated], labels[treated]
    ) + criterion(outputs["control"].squeeze(1)[~treated], labels[~treated])
    loss.backward()
    assert model.nodes["treated1"].weight.grad is not None
    assert model.nodes["control1"].weight.grad is not None


def test_tabular_uplift_s_example() -> None:
    """
    処置を入力に入れる表の行の効果の例が, 確認と形の推定と組み立てを通り,
    結果の予測を負にならない縛り無しに (バッチ, 1) で出し, 処置の列を 1 と
    0 にした予測の差で効果を数えられ, 処置の列まで勾配が届くことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_modelcontrol import build_model

    # 確認と形の推定 (特徴の 16 列 + 処置の 1 列)
    spec = load_example("tabular_uplift_s")
    assert validate(spec) == []
    result = infer(spec)
    assert spec["inputs"]["x"]["shape"] == [8, 17]
    assert result["outputs"]["outcome"]["shape"] == [8, 1]

    # 例と違う行の数での結果の予測 (負にならない縛りの無いロジット)
    model = build_model(spec, seed=0).eval()
    features = torch.randn(6, 16)
    treatment = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    rows = torch.cat([features, treatment.unsqueeze(1)], dim=1)
    with torch.no_grad():
        outcome = model(rows)
    assert outcome.shape == (6, 1)

    # 処置の列を 1 と 0 にした 2 つの予測の差 (0 と 1 の結果は確率の差)
    treated_rows = rows.clone()
    treated_rows[:, -1] = 1.0
    control_rows = rows.clone()
    control_rows[:, -1] = 0.0
    with torch.no_grad():
        effect = (
            torch.sigmoid(model(treated_rows))
            - torch.sigmoid(model(control_rows))
        ).squeeze(1)
    assert effect.shape == (6,)
    assert bool((effect.abs() <= 1).all())

    # 額の結果の負の正解への二乗誤差での学習 (処置の列まで届く勾配)
    model.train()
    targets = torch.tensor([-2.0, 1.0, -0.5, 3.0, 0.0, -1.0])
    loss = nn.MSELoss()(model(rows).squeeze(1), targets)
    loss.backward()
    grad = model.nodes["outcome1"].weight.grad
    assert grad is not None
    assert bool((grad[:, -1] != 0).any())

    # 負にならない縛りの無い出力 (最後の層の偏りだけを負にした予測)
    with torch.no_grad():
        model.nodes["outcome2"].weight.zero_()
        model.nodes["outcome2"].bias.fill_(-5.0)
        outcome = model(rows)
    assert torch.allclose(outcome, torch.full((6, 1), -5.0))


def test_tabular_price_example() -> None:
    """
    値段を入力に入れる売れ行きの例が, 入力の幅を変えても売れた数の予測を
    (バッチ, 1) の負でない値で出し, 候補の値段ごとに予測し直せることと,
    値段の列まで勾配が届くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_modelcontrol import build_model

    # 例の形と, 例と違う行の数での売れた数の予測
    spec = load_example("tabular_price")
    result = infer(spec)
    assert result["outputs"]["units"]["shape"] == [8, 1]
    model = build_model(spec, seed=0).eval()
    rows = torch.randn(6, 17)
    with torch.no_grad():
        units = model(rows)
    assert units.shape == (6, 1)
    assert bool((units >= 0).all())

    # 入力の幅を書き換えた定義 (特徴の 24 列 + 値段の 1 列)
    wide = load_example("tabular_price")
    wide["inputs"]["x"]["shape"] = [8, 25]
    wide["nodes"]["units1"]["params"]["in_features"] = 25
    assert validate(wide) == []
    assert infer(wide)["outputs"]["units"]["shape"] == [8, 1]
    with torch.no_grad():
        units = build_model(wide, seed=0)(torch.randn(3, 25))
    assert units.shape == (3, 1)

    # 候補の値段ごとの予測 (元の値段の候補は 0 より大きく, 値段の列には
    # 標準化をかけた値を入れる. 最後の候補は記録の範囲の外でも負でない値)
    prices = torch.tensor([80.0, 100.0, 120.0, 3000.0])
    predictions = []
    for price in prices:
        varied = rows.clone()
        varied[:, -1] = (price - 100.0) / 20.0
        with torch.no_grad():
            predictions.append(model(varied).squeeze(1))
    table = torch.stack(predictions, dim=1)
    assert table.shape == (6, 4)
    assert bool((table >= 0).all())

    # 値段の列だけを変えたときの予測の違い (選び方の式は学習のスクリプトの
    # 側で行う)
    assert not torch.allclose(table[:, 0], table[:, 3])

    # 売れた数の二乗誤差での学習 (最初の層と値段の列まで届く勾配)
    model.train()
    inputs = rows.clone().requires_grad_(True)
    target = torch.tensor([[0.0], [1.0], [3.0], [2.0], [0.0], [5.0]])
    loss = nn.MSELoss()(model(inputs), target)
    loss.backward()
    assert model.nodes["units1"].weight.grad is not None
    assert inputs.grad is not None
    assert bool(inputs.grad[:, -1].abs().sum() > 0)


def test_tabular_demand_example() -> None:
    """
    需要の分位点の例が, 入力の幅と水準の数を変えても分位点を (バッチ,
    水準の数) で出し, 値が負にならず水準の順に下がらないことと, pinball
    loss で学べることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_modelcontrol import build_model

    # 例の形と, 例と違う行の数での分位点 (大きな値の入力も含める)
    spec = load_example("tabular_demand")
    result = infer(spec)
    assert result["outputs"]["quantiles"]["shape"] == [8, 9]
    model = build_model(spec, seed=0).eval()
    rows = torch.cat([torch.randn(5, 16), 50.0 * torch.randn(1, 16)])
    with torch.no_grad():
        quantiles = model(rows)
    assert quantiles.shape == (6, 9)
    assert bool((quantiles >= 0).all())
    assert bool((quantiles[:, 1:] >= quantiles[:, :-1]).all())

    # 入力の幅と水準の数を書き換えた定義 (学習に使う 24 列, 水準の 3 つ)
    wide = load_example("tabular_demand")
    wide["inputs"]["x"]["shape"] = [8, 24]
    wide["nodes"]["demand1"]["params"]["in_features"] = 24
    wide["nodes"]["demand2"]["params"]["out_features"] = 3
    assert validate(wide) == []
    assert infer(wide)["outputs"]["quantiles"]["shape"] == [8, 3]
    with torch.no_grad():
        narrow = build_model(wide, seed=0)(torch.randn(4, 24))
    assert narrow.shape == (4, 3)
    assert bool((narrow[:, 1:] >= narrow[:, :-1]).all())

    # pinball loss での学習 (水準ごとの pinball loss を水準と行で平均)
    model.train()
    levels = torch.linspace(0.1, 0.9, 9)
    target = torch.tensor([[0.0], [3.0], [7.0], [12.0], [1.0], [40.0]])
    error = target - model(rows)
    loss = torch.maximum(levels * error, (levels - 1.0) * error).mean()
    loss.backward()
    assert model.nodes["demand1"].weight.grad is not None
    assert bool(model.nodes["demand2"].weight.grad.abs().sum() > 0)


def test_pretrained_audio_example(tmp_path: Path) -> None:
    """
    学習済みの重みの音声の分類の例が, ML-EDA が書き出す配列と同じ名前で入力を
    受け取り, 学習済みの重みを読むノードの外に頭を持つことを確かめる関数

    頭だけ学習する作り方 (ML-Quest のテンプレート) は, 学習済みの重みを読むノードを
    全て止めるので, 頭が外に無いと学習するものが残らないため. 頭の幅と
    入力の形は, whisper-tiny と同じ次元の小さな設定を手元に保存して, 形の
    推定と組み立てで確かめる (ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 重みを読むのは backbone だけ (ネットワークを使わずに判定)
    spec = load_example("pretrained_audio_classifier")
    found = [
        node_name for node_name, node in spec["nodes"].items()
        if pretrained_info(node["unit"], node.get("params"), fetch=False)
    ]
    assert found == ["backbone"]
    backbone = spec["nodes"]["backbone"]
    assert backbone["unit"] == "hf.AutoAudioModel"
    assert backbone["params"] == {"model_name": "openai/whisper-tiny"}
    assert backbone["inputs"] == {"input_features": "input_features"}
    assert spec["inputs"]["input_features"]["shape"] == [2, 80, 3000]

    assert spec["outputs"] == {"logits": "head"}
    # 頭の前で, 本体の出力の全ての件に共通のずれをバッチ正規化で消す
    assert spec["nodes"]["norm"]["unit"] == "nn.BatchNorm1d"
    assert spec["nodes"]["norm"]["params"] == {"num_features": 384}
    assert spec["nodes"]["norm"]["inputs"] == "pool"
    assert spec["nodes"]["head"]["inputs"] == "norm"

    # whisper-tiny と同じ次元 (隠れ層 384, メルの数 80, フレームの数 3000)
    # で層を 1 つにした設定を保存し, 例のモデルの名前を差し替え
    transformers = pytest.importorskip("transformers")
    config = transformers.WhisperConfig(
        d_model=384, num_mel_bins=80, max_source_positions=1500,
        encoder_layers=1, decoder_layers=1, encoder_attention_heads=6,
        decoder_attention_heads=6, encoder_ffn_dim=64, decoder_ffn_dim=64,
        max_target_positions=8, vocab_size=20, pad_token_id=1,
        bos_token_id=2, eos_token_id=3, decoder_start_token_id=2
    )
    transformers.WhisperForConditionalGeneration(config).save_pretrained(
        tmp_path
    )
    backbone["params"] = {
        "model_name": str(tmp_path), "local_files_only": True
    }

    # 形の推定と組み立てで, 頭が隠れ層の幅を読み, クラスごとのスコアを出す
    result = infer(spec)
    assert result["ok"], result
    assert result["nodes"]["backbone"]["outputs"]["last_hidden_state"][
        "shape"
    ] == [2, 1500, 384]
    assert result["outputs"]["logits"]["shape"] == [2, 10]
    model = build_model(spec, seed=0).eval()
    with torch.no_grad():
        logits = model(input_features=torch.randn(2, 80, 3000))
    assert logits.shape == (2, 10)


def test_pretrained_speech_to_text_example(tmp_path: Path) -> None:
    """
    学習済みの重みの文字起こしの例が, ML-EDA が書き出す音声の特徴と教師の並び
    を受け, 学習済みのモデルの頭をそのまま使って語彙ごとのロジットを出すことを
    確かめる関数

    頭を作り直さないので, 学習の前のモデル (微調整の前の学習済みのモデル) と
    比べられる. whisper-tiny と同じ次元の小さな設定を手元に保存して, 形の
    推定と組み立てで確かめる (ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 重みを読むのは whisper だけで, その外にパラメータを持つノードは無い
    spec = load_example("pretrained_speech_to_text")
    found = [
        node_name for node_name, node in spec["nodes"].items()
        if pretrained_info(node["unit"], node.get("params"), fetch=False)
    ]
    assert found == ["whisper"] == list(spec["nodes"])
    whisper = spec["nodes"]["whisper"]
    assert whisper["unit"] == "hf.AutoModelForSpeechSeq2Seq"
    assert whisper["params"] == {"model_name": "openai/whisper-tiny"}
    assert whisper["inputs"] == {
        "input_features": "input_features",
        "decoder_input_ids": "decoder_input_ids",
    }
    assert spec["inputs"]["decoder_input_ids"]["dtype"] == "int64"
    assert spec["outputs"] == {"logits": "whisper:logits"}

    # 層を 1 つにした設定を保存し, 例のモデルの名前を差し替え
    transformers = pytest.importorskip("transformers")
    config = transformers.WhisperConfig(
        d_model=384, num_mel_bins=80, max_source_positions=1500,
        encoder_layers=1, decoder_layers=1, encoder_attention_heads=6,
        decoder_attention_heads=6, encoder_ffn_dim=64, decoder_ffn_dim=64,
        max_target_positions=32, vocab_size=20, pad_token_id=1,
        bos_token_id=2, eos_token_id=3, decoder_start_token_id=2
    )
    transformers.WhisperForConditionalGeneration(config).save_pretrained(
        tmp_path
    )
    whisper["params"] = {
        "model_name": str(tmp_path), "local_files_only": True
    }

    # 形の推定と組み立てで, 教師の並びの位置ごとに語彙のロジットを出す
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["logits"]["shape"] == [2, 16, 20]
    model = build_model(spec, seed=0).eval()
    ids = torch.tensor([[2, 5, 6], [2, 7, 3]])
    with torch.no_grad():
        logits = model(
            input_features=torch.randn(2, 80, 3000), decoder_input_ids=ids
        )
    assert logits.shape == (2, 3, 20)
    # 学習済みのモデルを直接呼んだときと同じロジット (頭を作り直していない)
    direct = transformers.WhisperForConditionalGeneration.from_pretrained(
        tmp_path
    ).eval()
    features = torch.randn(2, 80, 3000)
    with torch.no_grad():
        mine = model(input_features=features, decoder_input_ids=ids)
        theirs = direct(input_features=features, decoder_input_ids=ids).logits
    assert torch.allclose(mine, theirs, atol=1e-5)

    # 生成のように同じ音声で並びを伸ばして呼ぶと, エンコーダーは 1 回だけ
    # 計算し, 使い回しても直接呼んだときと同じロジット
    node = next(
        module for module in model.modules()
        if getattr(module, "seq2seq", False)
    )
    encoder = node.model.get_encoder()
    calls = []
    hook = encoder.register_forward_hook(lambda *args: calls.append(1))
    features = torch.randn(2, 80, 3000)
    with torch.no_grad():
        for length in (1, 2, 3):
            mine = model(
                input_features=features, decoder_input_ids=ids[:, :length]
            )
            theirs = direct(
                input_features=features, decoder_input_ids=ids[:, :length]
            ).logits
            assert torch.allclose(mine, theirs, atol=1e-5)
        assert len(calls) == 1
        # 別の音声では計算し直す
        model(input_features=features.clone(), decoder_input_ids=ids)
        assert len(calls) == 2
    # 重みを読み直すと計算し直す
    with torch.no_grad():
        model(input_features=features, decoder_input_ids=ids)
        model.load_state_dict(model.state_dict())
        model(input_features=features, decoder_input_ids=ids)
    assert len(calls) == 4
    # inference_mode の中では控えずに計算する
    with torch.inference_mode():
        inside = torch.randn(2, 80, 3000)
        for _ in range(2):
            model(input_features=inside, decoder_input_ids=ids)
    assert len(calls) == 6 and node.encoded is None
    # 学習の状態では使い回さず, 控えも捨てる
    with torch.no_grad():
        model(input_features=features, decoder_input_ids=ids)
    calls.clear()
    model.train()
    model(input_features=features, decoder_input_ids=ids)
    assert len(calls) == 1 and node.encoded is None
    hook.remove()


def test_pretrained_speech_to_text_ctc_example(tmp_path: Path) -> None:
    """
    CTC の文字起こしの例が, ML-EDA が書き出す波形を受け, 学習済みのモデルの頭
    をそのまま使って時間の刻みごとの語彙のロジットを出すことを確かめる関数

    wav2vec2-base-960h と同じ畳み込みの刻み方と語彙の大きさで, 幅と層を
    小さくした設定を手元に保存して, 形の推定と組み立てで確かめる
    (ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 重みを読むのは wav2vec だけで, その外にパラメータを持つノードは無い
    spec = load_example("pretrained_speech_to_text_ctc")
    found = [
        node_name for node_name, node in spec["nodes"].items()
        if pretrained_info(node["unit"], node.get("params"), fetch=False)
    ]
    assert found == ["wav2vec"] == list(spec["nodes"])
    wav2vec = spec["nodes"]["wav2vec"]
    assert wav2vec["unit"] == "hf.AutoModelForCTC"
    assert wav2vec["params"] == {"model_name": "facebook/wav2vec2-base-960h"}
    assert wav2vec["inputs"] == {"input_values": "input_values"}
    assert spec["inputs"]["input_values"]["shape"] == [2, 160000]
    assert spec["outputs"] == {"logits": "wav2vec:logits"}

    # 畳み込みの刻み方 (7 層) と語彙 (32) は既定のまま, 幅と層を小さく
    transformers = pytest.importorskip("transformers")
    config = transformers.Wav2Vec2Config(
        hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=16, conv_dim=(4,) * 7, num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2, vocab_size=32, pad_token_id=0
    )
    transformers.Wav2Vec2ForCTC(config).save_pretrained(tmp_path)
    wav2vec["params"] = {
        "model_name": str(tmp_path), "local_files_only": True
    }

    # 10 秒の波形は 499 の刻みになり, 刻みごとに語彙のロジットを出す
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["logits"]["shape"] == [2, 499, 32]
    model = build_model(spec, seed=0).eval()
    direct = transformers.Wav2Vec2ForCTC.from_pretrained(tmp_path).eval()
    values = torch.randn(2, 160000)
    with torch.no_grad():
        mine = model(input_values=values)
        theirs = direct(input_values=values).logits
    assert mine.shape == (2, 499, 32)
    # 学習済みのモデルを直接呼んだときと同じロジット (頭を作り直していない)
    assert torch.allclose(mine, theirs, atol=1e-5)


def test_pretrained_audio_segments_example(tmp_path: Path) -> None:
    """
    時間の区間の例が, ML-EDA が書き出す波形を受け, 学習済みの重みを読むノードの
    外に刻みごとの正規化と頭を持って, 時間の刻みごとのクラスのロジットを
    出すことを確かめる関数

    頭だけ学習する作り方 (ML-Quest のテンプレート) は, 学習済みの重みを読むノードを
    全て止めるので, 頭が外に無いと学習するものが残らないため. wav2vec2-base
    と同じ畳み込みの刻み方で, 幅と層を小さくした本体だけの設定を手元に保存
    して, 形の推定と組み立てで確かめる (ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 重みを読むのは backbone だけで, 正規化と頭はその外に置く
    spec = load_example("pretrained_audio_segments")
    found = [
        node_name for node_name, node in spec["nodes"].items()
        if pretrained_info(node["unit"], node.get("params"), fetch=False)
    ]
    assert found == ["backbone"]
    assert list(spec["nodes"]) == [
        "backbone", "to_features", "norm", "to_steps", "head"
    ]
    backbone = spec["nodes"]["backbone"]
    assert backbone["unit"] == "hf.AutoAudioModel"
    assert backbone["params"] == {"model_name": "facebook/wav2vec2-base"}
    assert backbone["inputs"] == {"input_values": "input_values"}
    assert spec["inputs"]["input_values"]["shape"] == [2, 160000]
    assert spec["outputs"] == {"logits": "head"}

    # 隠れ層の軸をチャンネルにしてバッチ正規化を掛け, 刻みの軸を戻して頭へ
    nodes = spec["nodes"]
    assert nodes["to_features"]["inputs"] == "backbone:last_hidden_state"
    assert nodes["norm"]["unit"] == "nn.BatchNorm1d"
    assert nodes["norm"]["params"] == {"num_features": 768}
    assert nodes["norm"]["inputs"] == "to_features"
    assert nodes["to_steps"]["inputs"] == "norm"
    for name in ("to_features", "to_steps"):
        assert nodes[name]["unit"] == "op.Transpose"
        assert nodes[name]["params"] == {"dim0": 1, "dim1": 2}
    assert nodes["head"]["params"] == {"in_features": 768, "out_features": 2}
    assert nodes["head"]["inputs"] == "to_steps"

    # 畳み込みの刻み方 (7 層) は既定のまま, 幅と層を小さくした本体だけを
    # 保存 (wav2vec2-base と同じく頭が無い). 例の幅も 8 に差し替え
    transformers = pytest.importorskip("transformers")
    config = transformers.Wav2Vec2Config(
        hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=16, conv_dim=(4,) * 7, num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2
    )
    transformers.Wav2Vec2Model(config).save_pretrained(tmp_path)
    backbone["params"] = {
        "model_name": str(tmp_path), "local_files_only": True
    }
    nodes["norm"]["params"] = {"num_features": 8}
    nodes["head"]["params"] = {"in_features": 8, "out_features": 3}

    # 10 秒の波形は 499 の刻みになり, 刻みごとに 3 クラスのロジットを出す
    result = infer(spec)
    assert result["ok"], result
    assert result["nodes"]["backbone"]["outputs"]["last_hidden_state"][
        "shape"
    ] == [2, 499, 8]
    assert result["outputs"]["logits"]["shape"] == [2, 499, 3]
    model = build_model(spec, seed=0).eval()
    state = model.state_dict()
    saved = transformers.Wav2Vec2Model.from_pretrained(tmp_path).state_dict()
    for key, value in saved.items():
        assert torch.equal(state[f"nodes.backbone.model.{key}"], value), key
    values = torch.randn(2, 160000)
    with torch.no_grad():
        logits = model(input_values=values)
        hidden = model.nodes["backbone"](
            input_values=values
        ).last_hidden_state
    assert logits.shape == (2, 499, 3)

    # 正規化は件と刻みをまたいで隠れ層の特徴ごとに掛かり, 頭は刻みごと
    norm, head = model.nodes["norm"], model.nodes["head"]
    expected = head(norm(hidden.transpose(1, 2)).transpose(1, 2))
    assert torch.allclose(logits, expected, atol=1e-6)


def test_pretrained_text_to_text_example(tmp_path: Path) -> None:
    """
    学習済みの重みの文から文への例が, ML-EDA が書き出す元の文の番号と教師の
    並びを受け, 学習済みのモデルの頭をそのまま使って語彙ごとのロジットを出す
    ことを確かめる関数

    層を 1 つにした小さな Marian を手元に保存して, 形の推定と組み立てで
    確かめる (ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 重みを読むのは marian だけで, その外にパラメータを持つノードは無い
    spec = load_example("pretrained_text_to_text")
    found = [
        node_name for node_name, node in spec["nodes"].items()
        if pretrained_info(node["unit"], node.get("params"), fetch=False)
    ]
    assert found == ["marian"] == list(spec["nodes"])
    marian = spec["nodes"]["marian"]
    assert marian["unit"] == "hf.AutoModelForSeq2SeqLM"
    assert marian["params"] == {"model_name": "Helsinki-NLP/opus-mt-ja-en"}
    assert marian["inputs"] == {
        "input_ids": "input_ids", "attention_mask": "attention_mask",
        "decoder_input_ids": "decoder_input_ids",
    }
    assert all(
        spec["inputs"][name]["dtype"] == "int64"
        for name in ("input_ids", "attention_mask", "decoder_input_ids")
    )
    assert spec["outputs"] == {"logits": "marian:logits"}

    # 層を 1 つにした設定を保存し, 例のモデルの名前を差し替え
    transformers = pytest.importorskip("transformers")
    config = transformers.MarianConfig(
        vocab_size=20, d_model=16, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=32, decoder_ffn_dim=32, max_position_embeddings=32,
        pad_token_id=19, eos_token_id=0, decoder_start_token_id=19
    )
    transformers.MarianMTModel(config).save_pretrained(tmp_path)
    marian["params"] = {"model_name": str(tmp_path), "local_files_only": True}

    # 形の推定と組み立てで, 教師の並びの位置ごとに語彙のロジットを出す
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["logits"]["shape"] == [2, 16, 20]
    model = build_model(spec, seed=0).eval()
    source = torch.tensor([[5, 6, 7, 0], [8, 0, 19, 19]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    ids = torch.tensor([[19, 5, 6], [19, 7, 0]])
    direct = transformers.MarianMTModel.from_pretrained(tmp_path).eval()

    # 学習済みのモデルを直接呼んだときと同じロジット (頭を作り直していない)
    with torch.no_grad():
        mine = model(
            input_ids=source, attention_mask=mask, decoder_input_ids=ids
        )
        theirs = direct(
            input_ids=source, attention_mask=mask, decoder_input_ids=ids
        ).logits
    assert mine.shape == (2, 3, 20)
    assert torch.allclose(mine, theirs, atol=1e-5)

    # 生成のように同じ元の文で並びを伸ばして呼ぶと, エンコーダーは 1 回
    # だけ計算し, 使い回しても直接呼んだときと同じロジット
    node = next(
        module for module in model.modules()
        if getattr(module, "seq2seq", False)
    )
    encoder = node.model.get_encoder()
    calls = []
    hook = encoder.register_forward_hook(lambda *args: calls.append(1))
    source, mask = source.clone(), mask.clone()
    with torch.no_grad():
        for length in (1, 2, 3):
            mine = model(
                input_ids=source, attention_mask=mask,
                decoder_input_ids=ids[:, :length]
            )
            theirs = direct(
                input_ids=source, attention_mask=mask,
                decoder_input_ids=ids[:, :length]
            ).logits
            assert torch.allclose(mine, theirs, atol=1e-5)
        assert len(calls) == 1
        # 別の元の文か, 別のマスクでは計算し直す
        model(
            input_ids=source.clone(), attention_mask=mask,
            decoder_input_ids=ids
        )
        assert len(calls) == 2
        model(
            input_ids=source, attention_mask=mask.clone(),
            decoder_input_ids=ids
        )
        assert len(calls) == 3
        # 同じ tensor の中身を書き換えると (版が上がるので) 計算し直す
        source[1, 1] = 9
        mine = model(
            input_ids=source, attention_mask=mask, decoder_input_ids=ids
        )
        theirs = direct(
            input_ids=source, attention_mask=mask, decoder_input_ids=ids
        ).logits
        assert len(calls) == 4
        assert torch.allclose(mine, theirs, atol=1e-5)
    # 学習の状態では使い回さず, 控えも捨てる
    model.train()
    model(input_ids=source, attention_mask=mask, decoder_input_ids=ids)
    assert len(calls) == 5 and node.encoded is None
    hook.remove()


def test_pretrained_image_to_text_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習済みの重みの画像から文への例が, ML-EDA が書き出す画像と教師の並びを
    受け, 学習済みのモデルの頭をそのまま使って語彙ごとのロジットを出すことを
    確かめる関数

    層を 1 つにした小さな ViT と GPT-2 の VisionEncoderDecoder を手元に
    保存して, 形の推定と組み立てで確かめる (ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        transformers のクラスの名前を差し替えるもの

    Returns
    ----------
    None
    """
    # 重みを読むのは vit_gpt2 だけで, その外にパラメータを持つノードは無い
    spec = load_example("pretrained_image_to_text")
    found = [
        node_name for node_name, node in spec["nodes"].items()
        if pretrained_info(node["unit"], node.get("params"), fetch=False)
    ]
    assert found == ["vit_gpt2"] == list(spec["nodes"])
    node_spec = spec["nodes"]["vit_gpt2"]
    assert node_spec["unit"] == "hf.AutoModelForImageTextToText"
    assert node_spec["params"] == {
        "model_name": "nlpconnect/vit-gpt2-image-captioning"
    }
    assert node_spec["inputs"] == {
        "pixel_values": "pixel_values",
        "decoder_input_ids": "decoder_input_ids",
    }
    assert spec["inputs"]["pixel_values"]["shape"] == [2, 3, 224, 224]
    assert spec["inputs"]["decoder_input_ids"]["dtype"] == "int64"
    assert spec["outputs"] == {"logits": "vit_gpt2:logits"}

    # 層を 1 つにした ViT と GPT-2 を組んで保存し, 例のモデルの名前と画像の
    # 大きさを差し替え
    transformers = pytest.importorskip("transformers")
    encoder = transformers.ViTConfig(
        image_size=32, patch_size=8, hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32
    )
    decoder = transformers.GPT2Config(
        vocab_size=20, n_positions=32, n_embd=24, n_layer=1, n_head=2,
        add_cross_attention=True, bos_token_id=19, eos_token_id=19
    )
    configs = transformers.VisionEncoderDecoderConfig
    config = configs.from_encoder_decoder_configs(encoder, decoder)
    config.decoder_start_token_id = 19
    config.pad_token_id = 19
    transformers.VisionEncoderDecoderModel(config=config).save_pretrained(
        tmp_path
    )
    node_spec["params"] = {
        "model_name": str(tmp_path), "local_files_only": True
    }
    spec["inputs"]["pixel_values"]["shape"] = [2, 3, 32, 32]

    # 形の推定と組み立てで, 教師の並びの位置ごとに語彙のロジットを出す
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["logits"]["shape"] == [2, 16, 20]
    model = build_model(spec, seed=0).eval()
    torch.manual_seed(0)
    pixels = torch.randn(2, 3, 32, 32)
    ids = torch.tensor([[19, 5, 6], [19, 7, 0]])
    direct = transformers.VisionEncoderDecoderModel.from_pretrained(
        tmp_path
    ).eval()

    # 学習済みのモデルを直接呼んだときと同じロジット (頭を作り直していない)
    with torch.no_grad():
        mine = model(pixel_values=pixels, decoder_input_ids=ids)
        theirs = direct(pixel_values=pixels, decoder_input_ids=ids).logits
    assert mine.shape == (2, 3, 20)
    assert torch.allclose(mine, theirs, atol=1e-5)

    # 生成のように同じ画像で並びを伸ばして呼ぶと, エンコーダーは 1 回だけ
    # 計算し, 使い回しても直接呼んだときと同じロジット
    node = next(
        module for module in model.modules()
        if getattr(module, "seq2seq", False)
    )
    calls = []
    hook = node.model.get_encoder().register_forward_hook(
        lambda *args: calls.append(1)
    )
    pixels = pixels.clone()
    with torch.no_grad():
        for length in (1, 2, 3):
            mine = model(
                pixel_values=pixels, decoder_input_ids=ids[:, :length]
            )
            theirs = direct(
                pixel_values=pixels, decoder_input_ids=ids[:, :length]
            ).logits
            assert torch.allclose(mine, theirs, atol=1e-5)
        assert len(calls) == 1
        # 別の画像では計算し直す
        model(pixel_values=pixels.clone(), decoder_input_ids=ids)
        assert len(calls) == 2
    hook.remove()

    # transformers の版に AutoModelForImageTextToText が無ければ, 古い名前
    # AutoModelForVision2Seq で読む
    from ml_modelcontrol.external import HuggingFaceModel

    newer = transformers.AutoModelForImageTextToText
    monkeypatch.delattr(transformers, "AutoModelForImageTextToText")
    monkeypatch.setattr(
        transformers, "AutoModelForVision2Seq", newer, raising=False
    )
    older = HuggingFaceModel(
        "AutoModelForImageTextToText", str(tmp_path), local_files_only=True
    ).eval()
    with torch.no_grad():
        assert torch.allclose(
            older(pixel_values=pixels, decoder_input_ids=ids).logits,
            direct(pixel_values=pixels, decoder_input_ids=ids).logits,
            atol=1e-5
        )
    monkeypatch.undo()

    # エンコーダーとデコーダーに分かれていないモデル (BLIP など) は, 案内
    # して止める
    blip = tmp_path / "blip"
    transformers.BlipForConditionalGeneration(transformers.BlipConfig(
        vision_config={"hidden_size": 16, "num_hidden_layers": 1,
                       "num_attention_heads": 2, "intermediate_size": 32,
                       "image_size": 32, "patch_size": 8},
        text_config={"vocab_size": 20, "hidden_size": 16,
                     "num_hidden_layers": 1, "num_attention_heads": 2,
                     "intermediate_size": 32,
                     "max_position_embeddings": 32},
        projection_dim=16
    )).save_pretrained(blip)
    with pytest.raises(ValueError, match="decoder_input_ids で受け取らない"):
        HuggingFaceModel(
            "AutoModelForImageTextToText", str(blip), local_files_only=True
        )
