# 公開の画像のモデルから特徴を取り出す部品 (hf.ImageFeatures). ネットワークは使
# わず, 重みが乱数の小さなモデルを保存して読む
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch

from ml_modelcontrol import build_model, export_python, get_unit, infer
from ml_modelcontrol.external import ImageFeatures

transformers = pytest.importorskip("transformers")

# 小さな Transformer の大きさ
SIZES = {"hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2,
         "intermediate_size": 16}

# DINOv2 と同じ平均と標準偏差
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def save_eyes(
    folder: Path, model: Any = None, side: int = 28,
    processor: Optional[Any] = None
) -> Any:
    """
    小さな画像のモデルと, 画像の前処理の設定を保存する関数

    Parameters
    ----------
    folder: Path
        保存先のディレクトリ
    model: Any = None
        保存するモデル, None の場合は 14 画素ずつ読む DINOv2
    side: int = 28
        前処理が作る画像の 1 辺
    processor: Optional[Any] = None
        画像の前処理, None の場合は DINOv2 と同じ平均と標準偏差のもの

    Returns
    ----------
    model: Any
        保存したモデル (評価の状態)
    """
    torch.manual_seed(0)
    if model is None:
        model = transformers.Dinov2Model(transformers.Dinov2Config(
            image_size=side, patch_size=14, hidden_size=8, mlp_ratio=2,
            num_hidden_layers=1, num_attention_heads=2
        ))
    if processor is None:
        processor = transformers.BitImageProcessor(
            size={"shortest_edge": side},
            crop_size={"height": side, "width": side},
            image_mean=MEAN, image_std=STD
        )
    model.save_pretrained(folder)
    processor.save_pretrained(folder)

    return model.eval()


def eyes_spec(folder: Path, side: int = 28, **options: Any) -> dict:
    """
    保存したモデルの特徴と, 画像全体の特徴を返す定義を作る関数

    Parameters
    ----------
    folder: Path
        モデルを保存したディレクトリ
    side: int = 28
        画像の 1 辺
    options: Any
        部品に足す設定

    Returns
    ----------
    spec: dict
        定義
    """
    spec = {
        "format_version": 1, "name": "eyes",
        "inputs": {"image": {"shape": [2, 3, side, side]}},
        "nodes": {"eyes": {
            "unit": "hf.ImageFeatures",
            "params": {"model_name": str(folder), "local_files_only": True,
                       **options},
            "inputs": {"image": "image"}
        }},
        "outputs": {"features": "eyes:features", "summary": "eyes:summary"}
    }

    return spec


def look(folder: Path, image: torch.Tensor) -> dict:
    """
    保存したモデルの部品に画像を渡し, 特徴を求める関数

    Parameters
    ----------
    folder: Path
        モデルを保存したディレクトリ
    image: torch.Tensor
        画像

    Returns
    ----------
    found: dict
        features と summary
    """
    model = build_model(eyes_spec(folder, image.shape[-1])).eval()
    with torch.no_grad():
        found = model(image=image)

    return found


def test_same_as_official(tmp_path: Path) -> None:
    """
    0 から 1 の画像を渡すと, 配布元の前処理を通したときと同じ特徴になり, 位置
    の特徴に先頭の印が入らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    source = save_eyes(tmp_path)
    pictures = np.random.default_rng(0).integers(
        0, 256, (2, 28, 28, 3), dtype=np.uint8
    )
    values = transformers.AutoImageProcessor.from_pretrained(tmp_path)(
        images=list(pictures), return_tensors="pt"
    )["pixel_values"]
    with torch.no_grad():
        wanted = source(pixel_values=values)
    image = torch.from_numpy(pictures).permute(0, 3, 1, 2) / 255.0
    found = look(tmp_path, image)
    assert found["features"].shape == (2, 4, 8)
    assert torch.allclose(
        found["features"], wanted.last_hidden_state[:, 1:], atol=1e-5
    )
    assert torch.allclose(found["summary"], wanted.pooler_output, atol=1e-5)

    # 形の推定と, 書き出したコードでも同じ
    spec = eyes_spec(tmp_path)
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["features"]["shape"] == [2, 4, 8]
    assert result["outputs"]["summary"]["shape"] == [2, 8]
    scope: dict = {}
    exec(export_python(spec), scope)
    with torch.no_grad():
        again = scope["Model"]().eval()(image)
    assert torch.equal(again["features"], found["features"])


@pytest.mark.parametrize("change, message", [
    (lambda x: x * 255, "渡した値は 0 から 255"),
    (lambda x: 2 * x - 1, "渡した値は -1 から 1"),
    (lambda x: (x - 0.45) / 0.225, "画素の正規化"),
    (lambda x: x * float("nan"), "渡した値は nan"),
    (lambda x: (x > 0.5).long(), "0 から 1 の小数"),
    (lambda x: x[:, :1], "RGB への変換"),
    (lambda x: x.permute(0, 2, 3, 1), "2 x 28 x 28 x 3"),
    (lambda x: x[0], "3 x 28 x 28"),
    (lambda x: torch.zeros(2, 3, 29, 28), "渡した画像は 29 x 28"),
    (lambda x: torch.zeros(2, 3, 28, 41), "28 x 42 など"),
    (lambda x: torch.zeros(2, 3, 5, 5), "14 x 14 など")
])
def test_wrong_images_stop(
    tmp_path: Path, change: Any, message: str
) -> None:
    """
    値の範囲, 色の数, 大きさが合わない画像では, 違う特徴を返さずに止まることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    change: Any
        正しい画像から, 間違えた画像を作る関数
    message: str
        エラーに入る文

    Returns
    ----------
    None
    """
    save_eyes(tmp_path)
    image = torch.rand(2, 3, 28, 28)
    image[0, 0, 0, :2] = torch.tensor([0.0, 1.0])
    model = build_model(eyes_spec(tmp_path)).eval()
    assert model(image=image)["features"].shape == (2, 4, 8)
    with pytest.raises(ValueError, match=message):
        model(image=change(image))


def test_color_order_and_scale(tmp_path: Path) -> None:
    """
    青, 緑, 赤の順で受け取るモデルと, 平均を引かないモデルでも, 配布元の前処理
    と同じ値に直すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    processor = transformers.MobileViTImageProcessor(
        size={"shortest_edge": 28}, crop_size={"height": 28, "width": 28}
    )
    source = save_eyes(tmp_path, processor=processor)
    image = torch.rand(1, 3, 28, 28)
    with torch.no_grad():
        wanted = source(pixel_values=image.flip(1)).last_hidden_state
    found = look(tmp_path, image)
    assert torch.allclose(found["features"], wanted[:, 1:], atol=1e-5)


def test_layouts_are_the_same(tmp_path: Path) -> None:
    """
    register のあるモデル, 縦横に並べて返すモデル, 段を重ねるモデルのどれでも,
    左上から行の順に並んだ位置の特徴だけを返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 先頭に CLS と register 4 つが付くモデル
    marked = save_eyes(tmp_path / "marked", (
        transformers.Dinov2WithRegistersModel(
            transformers.Dinov2WithRegistersConfig(
                image_size=28, patch_size=14, hidden_size=8, mlp_ratio=2,
                num_hidden_layers=1, num_attention_heads=2,
                num_register_tokens=4
            )
        )
    ))
    image = torch.rand(2, 3, 28, 42)
    values = (image - torch.tensor(MEAN)[:, None, None]) / torch.tensor(
        STD
    )[:, None, None]
    with torch.no_grad():
        wanted = marked(pixel_values=values)
    found = look(tmp_path / "marked", image)
    assert found["features"].shape == (2, 6, 8)
    assert torch.allclose(
        found["features"], wanted.last_hidden_state[:, 5:], atol=1e-5
    )

    # (件数, チャンネル, 高さ, 幅) で返すモデル
    square = save_eyes(tmp_path / "square", transformers.ResNetModel(
        transformers.ResNetConfig(
            embedding_size=8, hidden_sizes=[8, 16], depths=[1, 1],
            layer_type="basic"
        )
    ), side=64)
    image = torch.rand(2, 3, 32, 64)
    values = (image - torch.tensor(MEAN)[:, None, None]) / torch.tensor(
        STD
    )[:, None, None]
    with torch.no_grad():
        wanted = square(pixel_values=values)
    found = look(tmp_path / "square", image)
    assert found["features"].shape == (2, 32, 16)
    assert torch.allclose(
        found["features"][:, 9], wanted.last_hidden_state[:, :, 1, 1],
        atol=1e-5
    )
    assert torch.allclose(
        found["summary"], wanted.pooler_output[:, :, 0, 0], atol=1e-5
    )

    # 段を重ねるごとに縦横が半分になるモデル. 段の分まで割り切れない大きさは,
    # 途中で余白が入って位置がずれるので止める
    save_eyes(tmp_path / "stages", transformers.SwinModel(
        transformers.SwinConfig(
            image_size=32, patch_size=4, embed_dim=8, depths=[1, 1],
            num_heads=[1, 2], window_size=2
        )
    ), side=32)
    found = look(tmp_path / "stages", torch.rand(2, 3, 32, 32))
    assert found["features"].shape == (2, 16, 16)
    with pytest.raises(ValueError, match="高さが 8 の倍数"):
        look(tmp_path / "stages", torch.rand(2, 3, 36, 36))


def test_fixed_size_and_other_layouts_stop(tmp_path: Path) -> None:
    """
    決まった大きさだけを受け取るモデルに別の大きさを渡したときと, 特徴が位置ご
    とに並ばないモデルでは, 直し方か理由を伝えて止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_eyes(tmp_path / "vit", transformers.ViTModel(
        transformers.ViTConfig(image_size=16, patch_size=8, **SIZES)
    ), side=16)
    with pytest.raises(ValueError, match="学習したときの 16 x 16 にそろえて"):
        look(tmp_path / "vit", torch.rand(2, 3, 32, 32))

    # 位置の特徴の後ろに, 物体を探すための値を並べるモデル
    save_eyes(tmp_path / "yolos", transformers.YolosModel(
        transformers.YolosConfig(
            image_size=[16, 16], patch_size=8, num_detection_tokens=20,
            **SIZES
        )
    ), side=16)
    with pytest.raises(ValueError, match="位置ごとに 1 つずつ並んでいない"):
        look(tmp_path / "yolos", torch.rand(2, 3, 16, 16))


def test_random_weights_are_not_used(tmp_path: Path) -> None:
    """
    配布元の重みに無い層を, 乱数のまま使わないことを確かめる関数. 画像全体の
    特徴を作る層だけが無ければ先頭の印を使い, ほかの層が無ければ止まる

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    config = transformers.ViTConfig(image_size=16, patch_size=8, **SIZES)
    source = save_eyes(tmp_path / "bare", transformers.ViTModel(
        config, add_pooling_layer=False
    ), side=16)
    image = torch.rand(2, 3, 16, 16)
    values = (image - torch.tensor(MEAN)[:, None, None]) / torch.tensor(
        STD
    )[:, None, None]
    with torch.no_grad():
        wanted = source(pixel_values=values).last_hidden_state
    found = look(tmp_path / "bare", image)
    assert torch.allclose(found["summary"], wanted[:, 0], atol=1e-5)

    # 重みを読まずに作り, 保存した重みを後から読んでも (推論のとき) 同じ
    spec = eyes_spec(tmp_path / "bare", 16)
    trained = build_model(spec)
    spec["nodes"]["eyes"]["params"]["pretrained"] = False
    later = build_model(spec).eval()
    later.load_state_dict(trained.state_dict())
    with torch.no_grad():
        assert torch.equal(later(image=image)["summary"], found["summary"])

    # 途中の層の重みが無いファイル
    safetensors = pytest.importorskip("safetensors.torch")
    path = tmp_path / "bare" / "model.safetensors"
    weights = {name: value for name, value in
               safetensors.load_file(path).items() if "mlp" not in name
               and "intermediate" not in name}
    assert len(weights) < len(source.state_dict())
    safetensors.save_file(weights, path, metadata={"format": "pt"})
    with pytest.raises(ValueError, match="乱数のままの層がある"):
        look(tmp_path / "bare", image)


def test_needs_preprocessing_record(tmp_path: Path) -> None:
    """
    画像の前処理の設定が無いモデルは, 値の直し方が分からないので断ることを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_eyes(tmp_path)
    (tmp_path / "preprocessor_config.json").unlink()
    with pytest.raises(ValueError, match="preprocessor_config.json"):
        look(tmp_path, torch.rand(2, 3, 28, 28))


def test_half_precision_weights(tmp_path: Path) -> None:
    """
    半分の精度で配られた重みでも, 後ろの層にそのまま渡せる精度の特徴を返すこと
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_eyes(tmp_path).half().save_pretrained(tmp_path)
    found = look(tmp_path, torch.rand(2, 3, 28, 28))
    assert found["features"].dtype == torch.float32


def test_gradient_reaches_image(tmp_path: Path) -> None:
    """
    重みを固定しても, 特徴から画像まで微分が届くことを確かめる関数 (式で作った
    画像の特徴を, 手本の特徴に近づける課題のため)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_eyes(tmp_path)
    model = build_model(eyes_spec(tmp_path)).eval().requires_grad_(False)
    image = torch.rand(2, 3, 28, 28, requires_grad=True)
    model(image=image)["features"].square().mean().backward()
    assert image.grad is not None and float(image.grad.abs().sum()) > 0


@pytest.mark.parametrize("resize", [False, True])
def test_many_pictures_are_computed_in_groups(
    tmp_path: Path, monkeypatch: Any, resize: bool
) -> None:
    """
    勾配の要らない計算では, 決めた画素の数を超えないように何枚かずつ計算し, 1 枚
    ずつ計算したときと同じ特徴を返すことと, 勾配の要る計算は分けないことを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: Any
        差し替え
    resize: bool
        モデルが学習した大きさに変えてから渡すか (変えた後の大きさで分ける)

    Returns
    ----------
    None
    """
    save_eyes(tmp_path)
    monkeypatch.setattr(ImageFeatures, "most", 2 * 28 * 28)
    side = 70 if resize else 28
    spec = eyes_spec(tmp_path, side, **({"resize": True} if resize else {}))
    model = build_model(spec).eval().requires_grad_(False)
    sizes: list[int] = []
    model.nodes["eyes"].body.register_forward_pre_hook(
        lambda _, given, named: sizes.append(len(named["pixel_values"])),
        with_kwargs=True
    )
    image = torch.rand(5, 3, side, side)
    found = model(image=image)
    assert sizes == [2, 2, 1]
    alone = [model(image=part) for part in image.split(1)]
    for name, value in found.items():
        joined = torch.cat([item[name] for item in alone])
        assert torch.allclose(value, joined, atol=1e-5)

    # 書き出したコードも, 渡した枚数に合わせて分ける
    scope: dict = {}
    exec(export_python(spec), scope)
    scope["ImageFeatures"].most = 2 * 28 * 28
    copied = scope["Model"]().eval()
    with torch.no_grad():
        again = copied(image)
    assert torch.allclose(again["features"], found["features"], atol=1e-5)

    # 学習するモデルが作った画像と, 重みも学習するとき
    sizes.clear()
    model(image=image.requires_grad_())["summary"].sum().backward()
    model.requires_grad_(True)
    model(image=image.detach())["summary"].sum().backward()
    assert sizes == [5, 5] and image.grad is not None


@pytest.mark.parametrize("side", [12, 28, 70])
def test_own_size_is_same_as_official(tmp_path: Path, side: int) -> None:
    """
    resize を選ぶと, 小さい画像も大きい画像も, 配布元の前処理で大きさを変えた
    ときと同じ特徴になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    side: int
        画像の 1 辺

    Returns
    ----------
    None
    """
    source = save_eyes(tmp_path)

    # 配布元の前処理は, 縦と横の補間の間でも 0 から 255 に切るので, 切られない
    # 値で比べる
    pictures = np.random.default_rng(0).integers(
        80, 176, (2, side, side, 3), dtype=np.uint8
    )
    values = transformers.AutoImageProcessor.from_pretrained(tmp_path)(
        images=list(pictures), return_tensors="pt"
    )["pixel_values"]
    spec = eyes_spec(tmp_path, side, resize=True)
    model = build_model(spec).eval()
    image = torch.from_numpy(pictures).permute(0, 3, 1, 2) / 255.0
    with torch.no_grad():
        fitted = model.nodes["eyes"].fitted(image)
        wanted = source(pixel_values=values).last_hidden_state[:, 1:]
        found = model(image=image)["features"]

    # 配布元の前処理は, 大きさを変えた後の値を 256 段階に丸める
    scale, shift = (torch.tensor(item)[:, None, None] for item in (STD, MEAN))
    assert torch.allclose(fitted, values * scale + shift, atol=1.5 / 255)
    assert torch.allclose(found, wanted, atol=0.1)

    # 形の推定と, 書き出したコードでも同じ
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["features"]["shape"] == [2, 4, 8]
    scope: dict = {}
    exec(export_python(spec), scope)
    with torch.no_grad():
        again = scope["Model"]().eval()(image)["features"]
    assert torch.equal(again, found)


def test_own_size_takes_any_picture(tmp_path: Path) -> None:
    """
    resize を選ぶと, 縦と横の比の違う画像も読め, 値の範囲は今までどおり確かめ,
    選ばなければ大きさの違う画像で止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_eyes(tmp_path)
    usual, fitting = (build_model(eyes_spec(tmp_path, **more)).eval()
                      for more in ({}, {"resize": True}))
    assert list(usual.state_dict()) == list(fitting.state_dict())
    square = torch.rand(2, 3, 28, 28)
    with torch.no_grad():
        for name, value in usual(image=square).items():
            assert torch.equal(fitting(image=square)[name], value)
        for sides in ((20, 33), (5, 5), (90, 41)):
            found = fitting(image=torch.rand(2, 3, *sides))
            assert found["features"].shape == (2, 4, 8)
        with pytest.raises(ValueError, match="渡した画像は 20 x 33"):
            usual(image=torch.rand(2, 3, 20, 33))
        with pytest.raises(ValueError, match="渡した値は 0 から 9"):
            fitting(image=torch.ones(2, 3, 20, 33) * torch.tensor([0, 9.0, 1])[
                :, None, None
            ])


def test_own_size_keeps_patterns(tmp_path: Path) -> None:
    """
    縮めるときに, 細かいしま模様が別の太いしま模様に化けず, 元の大きさの画像ま
    で微分が届くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_eyes(tmp_path)
    model = build_model(eyes_spec(tmp_path, resize=True)).eval()
    lines = (torch.arange(90) % 2).float().expand(1, 3, 90, 90).clone()
    small = model.nodes["eyes"].fitted(lines)
    assert small.shape == (1, 3, 28, 28)
    assert float((small[..., 2:-2] - 0.5).abs().max()) < 0.1

    model.requires_grad_(False)
    image = torch.rand(2, 3, 12, 12, requires_grad=True)
    model(image=image)["summary"].square().mean().backward()
    assert image.grad is not None and bool((image.grad != 0).all())


def test_registry() -> None:
    """
    部品の一覧に, 0 から 1 の画像の入力と, 2 つの出力が出ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    unit = get_unit("hf.ImageFeatures")
    assert unit.available and unit.source == "transformers"
    assert [port.name for port in unit.inputs] == ["image"]
    assert [port.name for port in unit.outputs] == ["features", "summary"]
    assert unit.offline == {"pretrained": False}
    assert unit.params[-1].name == "resize" and not unit.params[-1].default
