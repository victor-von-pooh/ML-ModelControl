# 公開の VAE で画像と潜在表現の間を行き来する部品 (hf.LatentEncoder と
# hf.LatentDecoder). ネットワークは使わず, 重みが乱数の小さな VAE を保存して読む
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from ml_modelcontrol import (
    build_model, export_python, get_unit, infer, latents, pretrained_info
)
from ml_modelcontrol.grouped import in_groups

# 小さな VAE の大きさと, 潜在表現の大きさをそろえる値
SIZES = {
    "block_out_channels": (4, 8), "layers_per_block": 1,
    "down_block_types": ("DownEncoderBlock2D",) * 2,
    "up_block_types": ("UpDecoderBlock2D",) * 2, "norm_num_groups": 2,
    "latent_channels": 4, "scaling_factor": 0.5, "shift_factor": 0.25
}


def save_vae(folder: Path, small: bool = False, **changes: Any) -> Any:
    """
    小さな VAE を保存する関数

    Parameters
    ----------
    folder: Path
        保存先のディレクトリ
    small: bool = False
        AutoencoderTiny にするか (偽なら AutoencoderKL)
    **changes: Any
        替える設定

    Returns
    ----------
    vae: Any
        保存した VAE
    """
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    if small:
        vae = diffusers.AutoencoderTiny(**{
            "encoder_block_out_channels": (8, 8),
            "decoder_block_out_channels": (8, 8),
            "num_encoder_blocks": (1, 1), "num_decoder_blocks": (1, 1),
            **changes
        })
    else:
        vae = diffusers.AutoencoderKL(**{**SIZES, **changes})
    vae.save_pretrained(folder)

    return vae.eval()


def latent_spec(folder: Path, side: int = 16, **params: Any) -> dict:
    """
    画像を潜在表現に縮め, 画像に戻す定義を作る関数

    Parameters
    ----------
    folder: Path
        VAE を保存したディレクトリ
    side: int = 16
        画像の 1 辺
    **params: Any
        2 つの部品の両方に足す引数

    Returns
    ----------
    spec: dict
        定義
    """
    params = {"model_name": str(folder), "local_files_only": True, **params}
    spec = {
        "format_version": 1, "name": "latents",
        "inputs": {"image": {"shape": [2, 3, side, side]}},
        "nodes": {
            "shrink": {"unit": "hf.LatentEncoder", "params": params,
                       "inputs": {"image": "image"}},
            "back": {"unit": "hf.LatentDecoder", "params": params,
                     "inputs": {"latent": "shrink"}}
        },
        "outputs": {"latent": "shrink", "image": "back"}
    }

    return spec


@pytest.mark.parametrize("changes, center, factor", [
    ({}, 0.25, 0.5),
    ({"shift_factor": None}, 0.0, 0.5),
    # チャンネルごとの平均と標準偏差を持つ VAE
    ({"shift_factor": None, "latents_mean": [1, 2, 3, 4],
      "latents_std": [1, 2, 4, 8]}, [1, 2, 3, 4], [0.5, 0.25, 0.125, 0.0625]),
    # 前後に畳み込みを挟まない VAE
    ({"use_quant_conv": False, "use_post_quant_conv": False}, 0.25, 0.5)
])
def test_same_as_official(
    changes: dict, center: Any, factor: Any, tmp_path: Path
) -> None:
    """
    0 から 1 の画像を渡すと, 配布元の手順で -1 から 1 に直して縮め, 大きさをそ
    ろえた値と同じになり, 戻した画像も同じになることを確かめる関数
    """
    vae = save_vae(tmp_path, **changes)
    model = build_model(latent_spec(tmp_path)).eval()
    image = torch.rand(2, 3, 16, 16)
    center, factor = [torch.tensor(value).float().reshape(-1, 1, 1)
                      for value in (center, factor)]
    with torch.no_grad():
        found = model(image=image)
        mean = vae.encode(image * 2 - 1).latent_dist.mean
        back = (vae.decode(mean).sample + 1) / 2
    assert found["latent"].shape == (2, 4, 8, 8)
    assert torch.allclose(found["latent"], (mean - center) * factor, atol=1e-5)
    assert torch.allclose(found["image"], back.clamp(0, 1), atol=1e-5)


def test_small_vae_is_same_as_official(tmp_path: Path) -> None:
    """
    平均だけを返す小さな VAE (TAESD の形) でも, 配布元の手順と同じ値になること
    を確かめる関数
    """
    vae = save_vae(tmp_path, small=True)
    model = build_model(latent_spec(tmp_path)).eval()
    image = torch.rand(2, 3, 16, 16)
    with torch.no_grad():
        found = model(image=image)
        latent = vae.encode(image * 2 - 1).latents
        back = (vae.decode(latent).sample + 1) / 2
    assert torch.allclose(found["latent"], latent, atol=1e-5)
    assert torch.allclose(found["image"], back.clamp(0, 1), atol=1e-5)


def test_each_part_holds_its_own_side(tmp_path: Path) -> None:
    """
    縮める部品は戻す側の重みを持たず, 戻す部品は縮める側の重みを持たないことを
    確かめる関数
    """
    vae = save_vae(tmp_path)
    model = build_model(latent_spec(tmp_path))
    shrink, back = [sum(value.numel() for value in model.nodes[name]
                        .parameters()) for name in ("shrink", "back")]
    assert shrink + back == sum(value.numel() for value in vae.parameters())
    assert 0 < shrink and 0 < back


@pytest.mark.parametrize("image, words", [
    (torch.rand(2, 3, 16, 16) * 255, "0 から 1 の小数"),
    (torch.rand(2, 3, 16, 16) * 2 - 1, "0 から 1 の小数"),
    (torch.full((2, 3, 16, 16), float("nan")), "0 から 1 の小数"),
    (torch.zeros(2, 3, 16, 16, dtype=torch.uint8), "0 から 1 の小数"),
    (torch.rand(2, 1, 16, 16), "「RGB への変換」"),
    (torch.rand(3, 16, 16), "(件数, 3, 高さ, 幅)"),
    (torch.rand(2, 3, 17, 16), "「画像のリサイズ」で 16 x 16")
])
def test_wrong_image_stops(
    image: torch.Tensor, words: str, tmp_path: Path
) -> None:
    """
    値の範囲, 色の数, 大きさが違う画像は, 直し方を伝えて止まることを確かめる関
    数
    """
    save_vae(tmp_path)
    model = build_model(latent_spec(tmp_path))
    with pytest.raises(Exception) as error:
        model(image=image)
    assert words in str(error.value)


def test_latent_of_other_vae_stops(tmp_path: Path) -> None:
    """
    チャンネルの数が違う潜在表現は, 画像に戻さずに止まることを確かめる関数
    """
    save_vae(tmp_path)
    back = build_model(latent_spec(tmp_path)).nodes["back"]
    with pytest.raises(ValueError, match="同じものにします"):
        back(torch.rand(2, 16, 8, 8))


def test_gradient_passes_through_limit(tmp_path: Path) -> None:
    """
    戻した画像は 0 から 1 に収まり, 収めた画素からも潜在表現まで微分が届くこと
    を確かめる関数
    """
    save_vae(tmp_path)
    back = build_model(latent_spec(tmp_path)).nodes["back"]
    with torch.no_grad():
        # 全ての画素が 1 を超えるように, 最後の層の値を足す
        back.body.conv_out.bias += 100
    latent = torch.rand(1, 4, 8, 8, requires_grad=True)
    image = back(latent)
    assert float(image.detach().min()) == pytest.approx(1, abs=1e-3)
    assert float(image.detach().max()) == pytest.approx(1, abs=1e-3)
    image.sum().backward()
    assert float(latent.grad.abs().sum()) > 0


def group_sizes(model: Any) -> dict[str, list[int]]:
    """
    部品の中の VAE の層に, 1 回に何件ずつ渡したかを数え始める関数

    Parameters
    ----------
    model: Any
        縮める部品 (shrink) と戻す部品 (back) のあるモデル

    Returns
    ----------
    sizes: dict[str, list[int]]
        部品の名前から, 1 回ごとの件数 (後から計算した分も増える)
    """
    sizes: dict[str, list[int]] = {"shrink": [], "back": []}
    for name, counts in sizes.items():
        model.nodes[name].body.register_forward_pre_hook(
            lambda _, given, counts=counts: counts.append(len(given[0]))
        )

    return sizes


def allow_pixels(monkeypatch: Any, most: int) -> None:
    """
    1 回に計算する画素の数の合計を, 小さな画像でも分ける数に変える関数

    Parameters
    ----------
    monkeypatch: Any
        差し替え
    most: int
        画素の数の合計

    Returns
    ----------
    None
    """
    for unit in (latents.LatentEncoder, latents.LatentDecoder):
        monkeypatch.setattr(unit, "most", most)


@pytest.mark.parametrize("small", [False, True])
@pytest.mark.parametrize("learned", [False, True])
def test_large_images_are_computed_in_groups(
    small: bool, learned: bool, tmp_path: Path, monkeypatch: Any
) -> None:
    """
    勾配の要らない計算では, 決めた画素の数を超えないように何件かずつ計算し, 1
    件ずつ計算したときと同じ値を件の順に返すことを確かめる関数
    """
    save_vae(tmp_path, small)
    model = build_model(latent_spec(tmp_path)).eval().requires_grad_(learned)
    sizes = group_sizes(model)
    allow_pixels(monkeypatch, 2 * 16 * 16)
    image = torch.rand(5, 3, 16, 16)
    with torch.set_grad_enabled(not learned):
        found = model(image=image)
        assert sizes == {"shrink": [2, 2, 1], "back": [2, 2, 1]}
        alone = [model(image=part) for part in image.split(1)]
    for name, value in found.items():
        joined = torch.cat([item[name] for item in alone])
        assert torch.allclose(value, joined, atol=1e-5)
        assert not value.requires_grad

    # 1 件だけで決めた数を超える画像は 1 件ずつ
    allow_pixels(monkeypatch, 100)
    for counts in sizes.values():
        counts.clear()
    with torch.no_grad():
        model(image=image)
    assert sizes == {"shrink": [1] * 5, "back": [1] * 5}


def test_learned_images_are_not_split(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """
    勾配の要る計算は分けず, 重みと潜在表現に届く微分が変わらないことを確かめる
    関数
    """
    save_vae(tmp_path)
    model = build_model(latent_spec(tmp_path)).eval()
    sizes, image = group_sizes(model), torch.rand(5, 3, 16, 16)
    allow_pixels(monkeypatch, 2 * 16 * 16)
    model(image=image)["image"].sum().backward()
    assert sizes == {"shrink": [5], "back": [5]}
    assert all(value.grad is not None for value in model.parameters())

    # 重みを固定しても, 戻した画像から潜在表現を学ぶなら分けない
    back = model.requires_grad_(False).nodes["back"]
    latent = torch.rand(5, 4, 8, 8, requires_grad=True)
    back(latent).sum().backward()
    assert sizes["back"] == [5, 5] and latent.grad is not None


@pytest.mark.parametrize("side, sizes", [
    (32, [64]), (64, [16] * 4), (128, [4] * 16), (256, [1] * 64),
    (1024, [1] * 64)
])
def test_group_size_fits_pixels(side: int, sizes: list) -> None:
    """
    1 回に計算する件数を画像の大きさから決め, 件の順のまま全てつなぐことを確か
    める関数
    """
    counts: list[int] = []

    def compute(values: torch.Tensor) -> torch.Tensor:
        counts.append(len(values))
        return values

    made = in_groups(compute, torch.arange(64), side ** 2, False,
                     latents.LatentEncoder.most)
    assert torch.equal(made, torch.arange(64))
    assert counts == sizes


def test_half_precision_weights(tmp_path: Path) -> None:
    """
    半分の精度で配られた重みでも, ふつうの精度の画像を渡せることを確かめる関数
    """
    save_vae(tmp_path).half().save_pretrained(tmp_path)
    found = build_model(latent_spec(tmp_path))(image=torch.rand(2, 3, 16, 16))
    assert found["latent"].dtype == found["image"].dtype == torch.float32


@pytest.mark.parametrize("config, words", [
    ({"_class_name": "VQModel"}, "使える VAE ではありません"),
    ({"model_type": "vit"}, "使える VAE ではありません"),
    ({"_class_name": "AutoencoderKL", "in_channels": 1},
     "使える VAE ではありません"),
    (None, "VAE だけを配っている名前")
])
def test_other_models_are_refused(
    config: Any, words: str, tmp_path: Path
) -> None:
    """
    潜在表現の決まりが分からないモデルと, 設定の無いモデルは, 作るときに断るこ
    とを確かめる関数
    """
    pytest.importorskip("diffusers")
    if config is not None:
        (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(Exception) as error:
        build_model(latent_spec(tmp_path))
    assert words in str(error.value)


def test_missing_weights_are_refused(tmp_path: Path) -> None:
    """
    配布元の重みに無い層があれば, 乱数のまま使わずに断ることを確かめる関数
    """
    vae = save_vae(tmp_path)
    state = vae.state_dict()
    state.pop("decoder.conv_out.weight")
    safetensors = pytest.importorskip("safetensors.torch")
    safetensors.save_file(
        state, tmp_path / "diffusion_pytorch_model.safetensors"
    )
    with pytest.raises(Exception, match="decoder.conv_out.weight"):
        build_model(latent_spec(tmp_path))


def test_without_weights(tmp_path: Path) -> None:
    """
    重みを読まない設定なら, 設定のファイルだけから同じ形のモデルを作り, 保存し
    た重みを入れると同じ値になることを確かめる関数
    """
    save_vae(tmp_path)
    model = build_model(latent_spec(tmp_path)).eval()
    (tmp_path / "diffusion_pytorch_model.safetensors").unlink()
    empty = build_model(latent_spec(tmp_path, pretrained=False)).eval()
    empty.load_state_dict(model.state_dict())
    image = torch.rand(2, 3, 16, 16)
    with torch.no_grad():
        first, second = model(image=image), empty(image=image)
    assert torch.equal(first["latent"], second["latent"])
    assert torch.equal(first["image"], second["image"])


@pytest.mark.parametrize("standalone", [True, False])
def test_exported_code(standalone: bool, tmp_path: Path) -> None:
    """
    書き出した Python のコードが, 組み立てたモデルと同じ値になることを確かめる
    関数
    """
    save_vae(tmp_path)
    spec = latent_spec(tmp_path)
    model = build_model(spec).eval()
    code = export_python(spec, "Latents", standalone=standalone)
    assert ("ml_modelcontrol" in code) is not standalone
    names: dict = {}
    exec(code, names)
    copied = names["Latents"]().eval()
    copied.load_state_dict(model.state_dict())
    image = torch.rand(2, 3, 16, 16)
    with torch.no_grad():
        first, second = model(image=image), copied(image)
    assert torch.equal(first["latent"], second["latent"])
    assert torch.equal(first["image"], second["image"])

    # 書き出したコードも, 渡した件数に合わせて分ける
    if standalone:
        for name in ("LatentEncoder", "LatentDecoder"):
            names[name].most = 2 * 16 * 16
        image = torch.rand(5, 3, 16, 16)
        with torch.no_grad():
            for count in (1, 2, 3, 5):
                first, second = model(image=image[:count]), copied(
                    image[:count]
                )
                for name, value in first.items():
                    assert torch.allclose(value, second[name], atol=1e-5)


def test_shapes_and_terms(tmp_path: Path) -> None:
    """
    形の推定が潜在表現の大きさを返すことと, 手元の重みの利用条件は分からないと
    伝えることを確かめる関数
    """
    save_vae(tmp_path)
    found = infer(latent_spec(tmp_path))
    assert found["ok"], found
    assert found["outputs"]["latent"]["shape"] == [2, 4, 8, 8]
    assert found["outputs"]["image"]["shape"] == [2, 3, 16, 16]
    info = pretrained_info("hf.LatentEncoder", {"model_name": str(tmp_path)})
    assert info["unknown_reason"] == "local_file"


def test_listed_without_library() -> None:
    """
    ライブラリが無くても一覧には出し, 入れ方を伝えることを確かめる関数
    """
    for name in ("hf.LatentEncoder", "hf.LatentDecoder"):
        unit = get_unit(name)
        assert unit.available or "[diffusers]" in unit.reason
