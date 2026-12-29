# 公開のモデルの途中の層を選ぶ引数 (layer). ネットワークは使わず, 重みが乱数の
# 小さなモデルを保存して読む
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import pytest
import torch
from torch import nn

from ml_modelcontrol import (
    build_model, describe_units, export_python, get_unit, infer,
    save_hub_settings, validate
)
from ml_modelcontrol.external import HuggingFaceModel, LayerError

transformers = pytest.importorskip("transformers")

# 小さな Transformer の大きさ (層は 3 つ) と, 音のモデルの畳み込みの大きさ
SIZES = {"hidden_size": 8, "num_hidden_layers": 3, "num_attention_heads": 2,
         "intermediate_size": 16}
CONVS = {"conv_dim": (8, 8), "conv_stride": (5, 4), "conv_kernel": (10, 8),
         "num_feat_extract_layers": 2, "num_conv_pos_embeddings": 4,
         "num_conv_pos_embedding_groups": 2}

# 縦横を半分ずつにしながら段を重ねるモデルの大きさ
STAGES = {"hidden_sizes": [8, 16, 16, 32], "depths": [1, 2, 1, 1]}

# モデルの種類ごとの, 層か段の部品の場所 (前から順に探す. transformers の版によっ
# て違う) と, 選べる始めの番号. 「+」で終わる場所は, 段ごとに分かれた層を全てつな
# ぎ, 「-」で終わる場所は, 段の終わりの層だけを使う
PLACES = {
    "bert": (["encoder.layer"], 0),
    "dinov2": (["encoder.layer"], 0),
    "clip": (["encoder.layers"], 0),
    "hubert": (["encoder.layers"], 0),
    "wav2vec2": (["encoder.layers"], 0),
    "whisper": (["layers"], 0),
    "resnet": (["encoder.stages"], 0),
    "swin": (["encoder.layers"], 0),
    # 途中の出力の並びが, 1 つ目の段の後から始まる種類
    "segformer": (["stages", "encoder.layer_norm"], 1),
    "mobilenet_v2": (["layer"], 1),
    "poolformer": (["encoder.block-"], 1),
    # 段の区切りが無く, 並びの最後に余分な 1 つが付く種類
    "pvt": (["encoder.block+"], 1),
    # 並びの始めが, 渡した画像そのものの種類
    "dinov3_convnext": (["model.stages"], 1),
    # 途中の層だけ, 特徴を最後の次元に置いて返す種類
    "sam": (["vision_encoder.layers"], 0),
    "sam3_vit": (["layers"], 0)
}

# layer を持つ部品
LAYERED = ["hf.AudioFeatures", "hf.AutoAudioModel", "hf.AutoModel",
           "hf.AutoVisionModel", "hf.ImageFeatures", "hf.TextFeatures"]


def newer(name: str) -> Any:
    """
    新しい版の transformers だけにあるモデルのクラスを返す関数

    Parameters
    ----------
    name: str
        クラスの名前

    Returns
    ----------
    found: Any
        クラス (AutoModel で読めない版では, テストを飛ばす)
    """
    found = getattr(transformers, name, None)
    if found is None or found.config_class not in transformers.MODEL_MAPPING:
        pytest.skip(f"{name} を読める版の transformers が無い")

    return found


def make_body(name: str) -> tuple[str, Any, Any, dict]:
    """
    小さなモデルと, それを読む部品と, 渡す入力を作る関数

    Parameters
    ----------
    name: str
        モデルの種類

    Returns
    ----------
    made: tuple[str, Any, Any, dict]
        部品の名前, 保存するモデル, 部品が残す側のモデル, 入力の名前から値への
        辞書
    """
    torch.manual_seed(0)
    image = {"pixel_values": torch.rand(2, 3, 32, 32)}
    wave = {"input_values": torch.rand(2, 400)}
    text = {"input_ids": torch.randint(0, 20, (2, 5))}
    unit, given = "hf.AutoVisionModel", image
    if name == "bert":
        unit, given = "hf.AutoModel", text
        whole = transformers.BertModel(
            transformers.BertConfig(vocab_size=20, **SIZES)
        )
    elif name == "dinov2":
        whole = transformers.Dinov2Model(transformers.Dinov2Config(
            image_size=32, patch_size=8, mlp_ratio=2, hidden_size=8,
            num_hidden_layers=3, num_attention_heads=2
        ))
    elif name == "clip":
        whole = transformers.CLIPModel(transformers.CLIPConfig(
            text_config={**SIZES, "vocab_size": 20, "bos_token_id": 1,
                         "eos_token_id": 2, "pad_token_id": 0},
            vision_config={**SIZES, "image_size": 32, "patch_size": 8},
            projection_dim=4
        ))
    elif name == "resnet":
        whole = transformers.ResNetModel(transformers.ResNetConfig(
            embedding_size=8, hidden_sizes=[8, 16, 32], depths=[1, 1, 1]
        ))
    elif name == "swin":
        whole = transformers.SwinModel(transformers.SwinConfig(
            image_size=32, patch_size=4, embed_dim=8, depths=[1, 1],
            num_heads=[2, 2], window_size=2
        ))
    elif name == "segformer":
        whole = transformers.SegformerModel(transformers.SegformerConfig(
            **STAGES, num_attention_heads=[1, 2, 2, 4]
        ))
    elif name == "mobilenet_v2":
        whole = transformers.MobileNetV2Model(transformers.MobileNetV2Config(
            image_size=32, depth_multiplier=0.35
        ))
    elif name == "poolformer":
        whole = transformers.PoolFormerModel(
            transformers.PoolFormerConfig(**STAGES)
        )
    elif name == "pvt":
        whole = transformers.PvtModel(transformers.PvtConfig(
            **STAGES, image_size=32, num_attention_heads=[1, 2, 2, 4],
            mlp_ratios=[2, 2, 2, 2]
        ))
    elif name == "dinov3_convnext":
        whole = newer("DINOv3ConvNextModel")(
            transformers.DINOv3ConvNextConfig(**STAGES)
        )
    elif name == "sam":
        # 乱数の重みがほとんど 0 で, どの層の値も同じになる種類
        whole = newer("SamVisionModel")(transformers.SamVisionConfig(
            hidden_size=16, num_hidden_layers=3, num_attention_heads=2,
            image_size=32, patch_size=4, mlp_dim=32, window_size=2,
            global_attn_indexes=[2], output_channels=8
        ))
    elif name == "sam3_vit":
        whole = newer("Sam3ViTModel")(transformers.Sam3ViTConfig(
            hidden_size=16, num_hidden_layers=3, num_attention_heads=2,
            intermediate_size=32, image_size=32, patch_size=4, window_size=4,
            global_attn_indexes=[2], pretrain_image_size=32
        ))
    elif name == "hubert":
        unit, given = "hf.AutoAudioModel", wave
        whole = transformers.HubertModel(
            transformers.HubertConfig(**SIZES, **CONVS)
        )
    elif name == "wav2vec2":
        # 最後の正規化を層の外に置く種類
        unit, given = "hf.AutoAudioModel", wave
        whole = transformers.Wav2Vec2Model(transformers.Wav2Vec2Config(
            **SIZES, **CONVS, do_stable_layer_norm=True,
            feat_extract_norm="layer"
        ))
    else:
        unit = "hf.AutoAudioModel"
        given = {"input_features": torch.rand(2, 8, 20)}
        whole = transformers.WhisperModel(transformers.WhisperConfig(
            vocab_size=16, d_model=8, encoder_layers=3, decoder_layers=1,
            encoder_attention_heads=2, decoder_attention_heads=2,
            encoder_ffn_dim=16, decoder_ffn_dim=16, num_mel_bins=8,
            max_source_positions=10, pad_token_id=0, bos_token_id=1,
            eos_token_id=2, decoder_start_token_id=1
        ))
    whole.eval()
    side = whole
    if name in ("clip", "whisper"):
        side = whole.vision_model if name == "clip" else whole.get_encoder()

    return unit, whole, side, given


def body_spec(
    unit: str, folder: Path, given: dict, layer: Optional[int] = None,
    ports: tuple = ("last_hidden_state",)
) -> dict:
    """
    保存したモデルの出力をそのまま返す定義を作る関数

    Parameters
    ----------
    unit: str
        部品の名前
    folder: Path
        モデルを保存したディレクトリ
    given: dict
        入力の名前から値への辞書
    layer: Optional[int] = None
        何番目の層か, None の場合は書かない
    ports: tuple = ("last_hidden_state",)
        返す出力のポート

    Returns
    ----------
    spec: dict
        定義
    """
    params = {"model_name": str(folder), "local_files_only": True}
    if layer is not None:
        params["layer"] = layer
    spec = {
        "format_version": 1, "name": "body",
        "inputs": {
            name: {"shape": list(value.shape), **(
                {} if value.is_floating_point()
                else {"dtype": "int64"}
            )} for name, value in given.items()
        },
        "nodes": {"body": {
            "unit": unit, "params": params,
            "inputs": {name: name for name in given}
        }},
        "outputs": {port: f"body:{port}" for port in ports}
    }

    return spec


def run_body(spec: dict, given: dict) -> Any:
    """
    定義から評価の状態のモデルを作り, 勾配を求めずに計算する関数

    Parameters
    ----------
    spec: dict
        定義
    given: dict
        入力の名前から値への辞書

    Returns
    ----------
    found: Any
        モデルの出力 (出力が 1 つならその値)
    """
    model = build_model(spec).eval()
    with torch.no_grad():
        found = model(**given)

    return found


def find_layers(model: Any, name: str) -> list:
    """
    モデルの, 層か段の部品を順に並べる関数

    Parameters
    ----------
    model: Any
        モデル
    name: str
        モデルの種類

    Returns
    ----------
    layers: list
        部品の並び
    """
    modules = dict(model.named_modules())
    path = next(
        item for item in PLACES[name][0] if item.rstrip("+-") in modules
    )
    layers = list(modules[path.rstrip("+-")])
    if path.endswith("+"):
        layers = [layer for stage in layers for layer in stage]
    elif path.endswith("-"):
        layers = [stage[-1] for stage in layers]

    return layers


def watch_layers(model: Any, layers: list, given: dict) -> list:
    """
    最初の層に入る値と, それぞれの層が出す値を, 部品から直接取る関数

    モデルが返す途中の出力の並びは, 始めが何番目の層のものかがモデルによって違
    うので, 正しい答えには使わない

    Parameters
    ----------
    model: Any
        モデル
    layers: list
        層か段の部品の並び
    given: dict
        モデルに渡す入力

    Returns
    ----------
    values: list
        0 番目が最初の層に入る値, n 番目が n 番目の層が出す値
    """
    values: list = [None] * (len(layers) + 1)

    def keep(number: int, value: Any) -> None:
        while isinstance(value, (tuple, list)):
            value = value[0]
        values[number] = value.detach().clone()

    handles = [layers[0].register_forward_pre_hook(
        lambda layer, args: keep(0, args)
    )] + [
        layer.register_forward_hook(
            lambda layer, args, output, number=number: keep(number, output)
        ) for number, layer in enumerate(layers, 1)
    ]
    with torch.no_grad():
        model(**given)
    for handle in handles:
        handle.remove()

    return values


def same_places(found: torch.Tensor, wanted: torch.Tensor) -> bool:
    """
    部品が返した特徴が, 層の出した特徴と, 次元の並べ方のほかは同じかを返す関数

    隣の層との差がごく小さいモデルもあるので, 丸めの分も許さない

    Parameters
    ----------
    found: torch.Tensor
        部品が返した特徴
    wanted: torch.Tensor
        層の出した特徴

    Returns
    ----------
    same: bool
        同じなら True
    """
    views = [wanted]
    if wanted.ndim == 4:
        moved = wanted.permute(0, 3, 1, 2)
        views += [moved, wanted.flatten(2).transpose(1, 2),
                  moved.flatten(2).transpose(1, 2)]
    elif found.ndim == 4:
        views.append(wanted.transpose(1, 2).reshape(found.shape))
    same = any(
        view.shape == found.shape and torch.equal(view, found)
        for view in views
    )

    return same


@pytest.mark.parametrize("name", list(PLACES))
def test_layers_match_modules(tmp_path: Path, name: str) -> None:
    """
    n が n 番目の層か段の部品の出力, 0 が最初の層に入る値になり, 形の推定も同じ
    形を返すことと, 最後の番号が layer を書かないときと同じ値になること, 選べない
    番号を範囲を伝えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    name: str
        モデルの種類

    Returns
    ----------
    None
    """
    unit, whole, side, given = make_body(name)
    if name == "sam":
        for value in side.parameters():
            nn.init.normal_(value, std=0.1)
    whole.save_pretrained(tmp_path)
    layers, first = find_layers(side, name), PLACES[name][1]
    values = watch_layers(side, layers, given)
    count = len(layers)
    usual = run_body(body_spec(unit, tmp_path, given), given)
    for layer in range(first, count + 1):
        spec = body_spec(unit, tmp_path, given, layer)
        found = run_body(spec, given)
        if layer < count:
            assert same_places(found, values[layer]), layer
            assert found.ndim == usual.ndim
        else:
            assert torch.equal(found, usual)
        shape = infer(spec)["outputs"]["last_hidden_state"]["shape"]
        assert shape == list(found.shape)

        # 縦横に並ぶ特徴は, 特徴の数を 2 番目の次元に置く
        if found.ndim == 4:
            assert found.shape[2] == found.shape[3] <= 16

    # 隣の層どうしは違う値 (乱数の重みの ResNet は, transformers の版によって始め
    # の段が入力をそのまま返すので除く)
    assert name == "resnet" or not any(
        before.shape == after.shape and torch.equal(before, after)
        for before, after in zip(values[first:], values[first + 1:])
    )

    # 選べない番号
    for layer in {first - 1, count + 1} - {-1}:
        result = infer(body_spec(unit, tmp_path, given, layer))
        assert not result["ok"]
        assert f"{first} から {count} まで" in (
            result["nodes"]["body"]["error"]
        )


@pytest.mark.parametrize("name, normed", [
    ("bert", False), ("dinov2", True), ("wav2vec2", True)
])
def test_last_number_is_after_final_norm(
    tmp_path: Path, name: str, normed: bool
) -> None:
    """
    最後の層の後に正規化を置くモデルでも, 最後の番号では, 最後の層の部品の出力で
    なく, 正規化の後の値 (layer を書かないときと同じ値) を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    name: str
        モデルの種類
    normed: bool
        最後の層の後に正規化を置く種類か

    Returns
    ----------
    None
    """
    unit, whole, side, given = make_body(name)
    whole.save_pretrained(tmp_path)
    last = watch_layers(side, find_layers(side, name), given)[-1]
    found = run_body(body_spec(unit, tmp_path, given, 3), given)
    with torch.no_grad():
        official = side(**given).last_hidden_state
    assert torch.allclose(found, official, atol=1e-6)
    assert torch.allclose(found, last, atol=1e-6) != normed


def save_timm(folder: Path, name: str = "swin") -> Any:
    """
    小さな timm のモデルを保存する関数

    Parameters
    ----------
    folder: Path
        保存先のディレクトリ
    name: str = "swin"
        モデルの種類 (swin はチャンネルを最後に置いて返す)

    Returns
    ----------
    model: Any
        保存したモデル (評価の状態)
    """
    pytest.importorskip("timm")
    if not hasattr(transformers, "TimmWrapperConfig"):
        pytest.skip("timm のモデルを読める版の transformers が無い")
    torch.manual_seed(0)
    architecture, options = {
        "swin": ("swin_tiny_patch4_window7_224", {
            "img_size": [32, 64], "window_size": 2, "embed_dim": 8,
            "depths": [1, 1], "num_heads": [1, 2]
        }),
        "vit": ("vit_tiny_patch16_224", {
            "img_size": [32, 64], "patch_size": 8, "embed_dim": 16,
            "depth": 3, "num_heads": 2
        }),
        "resnet": ("resnet18", {
            "channels": [8, 16, 16, 32], "layers": [1, 1, 1, 1]
        })
    }[name]
    model = transformers.AutoModel.from_config(transformers.TimmWrapperConfig(
        architecture=architecture, num_labels=0, model_args=options
    ))
    model.save_pretrained(folder)

    return model.eval()


@pytest.mark.parametrize("name, shapes", [
    ("swin", [(8, 8, 16), (8, 8, 16), (16, 4, 8)]),
    ("vit", [(33, 16)] * 4),
    ("resnet", [(64, 8, 16), (8, 8, 16), (16, 4, 8), (16, 2, 4),
                (32, 1, 2)])
])
def test_timm_layers(tmp_path: Path, name: str, shapes: list) -> None:
    """
    timm のモデルでも, n が n 番目の層か段の部品の出力になり, 途中の層も最後の層
    と同じ並べ方 (ViT は先頭の印の付いた 1 列, ほかは (バッチ, チャンネル, 高さ,
    幅)) で返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    name: str
        モデルの種類
    shapes: list
        番号ごとの, 件数を除いた形

    Returns
    ----------
    None
    """
    inner = save_timm(tmp_path, name).timm_model
    given = {"pixel_values": torch.rand(2, 3, 32, 64)}
    layers = {
        "swin": lambda: list(inner.layers), "vit": lambda: list(inner.blocks),
        "resnet": lambda: [inner.layer1, inner.layer2, inner.layer3,
                           inner.layer4]
    }[name]()
    values = watch_layers(inner, layers, {"x": given["pixel_values"]})
    unit = "hf.AutoVisionModel"
    for layer, shape in enumerate(shapes):
        spec = body_spec(unit, tmp_path, given, layer)
        found = run_body(spec, given)
        assert found.shape == (2, *shape)
        assert infer(spec)["outputs"]["last_hidden_state"]["shape"] == [
            2, *shape
        ]
        assert layer == len(layers) or same_places(found, values[layer])
    assert torch.equal(
        found, run_body(body_spec(unit, tmp_path, given), given)
    )
    result = infer(body_spec(unit, tmp_path, given, len(shapes)))
    assert f"0 から {len(layers)} まで" in result["nodes"]["body"]["error"]


def test_unknown_order_stops(tmp_path: Path) -> None:
    """
    途中の出力が何番目の層のものかを確かめられないモデルでは, 推測した層の値を返
    さずに, 理由を伝えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 3 つの部品の途中の出力を, 1 つの並びにまとめて返す種類
    torch.manual_seed(0)
    transformers.CanineModel(
        transformers.CanineConfig(**SIZES)
    ).save_pretrained(tmp_path / "canine")
    given = {"input_ids": torch.randint(3, 50, (2, 32))}
    for layer in (0, 1, 3):
        result = infer(
            body_spec("hf.AutoModel", tmp_path / "canine", given, layer)
        )
        assert not result["ok"]
        assert "何番目の層の出力かを確かめられない" in (
            result["nodes"]["body"]["error"]
        )

    # 途中の特徴の名前が, 番号の付いた段と結び付かない timm のモデル
    save_timm(tmp_path / "timm")
    model = HuggingFaceModel(
        "AutoVisionModel", str(tmp_path / "timm"), local_files_only=True,
        layer=1
    )
    model.model.timm_model.feature_info = [
        {"module": "patch_embed"}, {"module": "norm"}
    ]
    with pytest.raises(LayerError, match="確かめられない"):
        model(pixel_values=torch.rand(2, 3, 32, 64))


@pytest.mark.parametrize("silent", [True, False])
def test_first_call_keeps_state(tmp_path: Path, silent: bool) -> None:
    """
    番号を確かめる計算が, 学習の状態, 重みと一緒に保存する値, 乱数の状態を変えな
    いことと, 真っ黒な画像を始めに渡しても同じ層を選ぶことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    silent: bool
        全て 0 の入力を始めに渡すか

    Returns
    ----------
    None
    """
    unit, whole, _, given = make_body("resnet")
    whole.save_pretrained(tmp_path)
    model = HuggingFaceModel(
        unit.removeprefix("hf."), str(tmp_path), local_files_only=True,
        layer=1
    ).train()
    model.model.embedder.eval()
    states = [module.training for module in model.modules()]
    before = torch.get_rng_state()
    start = given["pixel_values"] * (not silent)
    model(pixel_values=start)
    assert [module.training for module in model.modules()] == states
    assert torch.equal(torch.get_rng_state(), before)
    counts = [value for name, value in model.named_buffers()
              if name.endswith("num_batches_tracked")]
    assert {int(value) for value in counts} == {0, 1}
    assert model.place == {
        "first": 0, "last": 3, "shift": 0, "count": 4, "head": None
    }


def test_first_step_of_mixed_precision(tmp_path: Path) -> None:
    """
    混合精度で学習する始めの 1 歩から, 番号を確かめる計算をしない 2 歩目と同じ重み
    に勾配が届くことを確かめる関数

    古い torch では, 勾配を付けずに変換した重みの控えが, 続く計算でも使われた

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    unit, whole, _, given = make_body("bert")
    whole.save_pretrained(tmp_path)
    model = HuggingFaceModel(
        unit.removeprefix("hf."), str(tmp_path), local_files_only=True,
        layer=2
    ).train()
    # 確かめる計算 (勾配を求めない) の間だけ, 控えを使わない
    cached = []
    model.model.register_forward_pre_hook(lambda *_: cached.append(
        (torch.is_grad_enabled(), torch.is_autocast_cache_enabled())
    ))
    reached = []
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            found = model(**given).last_hidden_state
            assert torch.is_autocast_cache_enabled()
        found.float().square().sum().backward()
        reached.append({
            name for name, value in model.named_parameters()
            if value.grad is not None
        })
    assert reached[0] and reached[0] == reached[1]
    assert cached == [(False, False), (True, True), (True, True)]


@pytest.mark.parametrize("name", ["bert", "timm"])
@pytest.mark.parametrize("located", [False, True])
def test_threads_do_not_mix(tmp_path: Path, name: str, located: bool) -> None:
    """
    同じモデルを 2 つのスレッドから同時に呼んでも, 相手の入力の値が返らないことを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    name: str
        モデルの種類
    located: bool
        番号と層の対応を, 先に確かめておくか

    Returns
    ----------
    None
    """
    if name == "timm":
        save_timm(tmp_path, "vit")
        unit, key = "hf.AutoVisionModel", "pixel_values"
        values = [torch.zeros(1, 3, 32, 64), torch.ones(1, 3, 32, 64)]
    else:
        unit, whole, _, _ = make_body(name)
        whole.save_pretrained(tmp_path)
        key = "input_ids"
        values = [torch.full((1, 5), 3), torch.full((1, 5), 7)]

    def load() -> HuggingFaceModel:
        return HuggingFaceModel(
            unit.removeprefix("hf."), str(tmp_path), local_files_only=True,
            layer=2
        ).eval()

    def run(model: HuggingFaceModel, value: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return model(**{key: value}).last_hidden_state

    model = load()
    wanted = [run(model, value) for value in values]
    assert not torch.allclose(*wanted, atol=1e-4)
    for _ in range(20):
        # 始めの呼び出しが重なる場合は, 番号をまだ確かめていないモデルを使う
        model = model if located else load()
        gate = threading.Barrier(2)

        def start(value: torch.Tensor) -> torch.Tensor:
            gate.wait()
            return run(model, value)

        with ThreadPoolExecutor(2) as pool:
            found = list(pool.map(start, values))
        for one, other in zip(found, wanted):
            assert torch.allclose(one, other, atol=1e-4)


@pytest.mark.parametrize("name", ["bert", "segformer", "timm"])
def test_gradient_stops_at_layer(tmp_path: Path, name: str) -> None:
    """
    途中の層を選んだときの勾配が, その層までの重みだけに届くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    name: str
        モデルの種類

    Returns
    ----------
    None
    """
    if name == "timm":
        save_timm(tmp_path, "vit")
        unit, given = "hf.AutoVisionModel", {
            "pixel_values": torch.rand(2, 3, 32, 64)
        }
    else:
        unit, whole, _, given = make_body(name)
        whole.save_pretrained(tmp_path)
    model = HuggingFaceModel(
        unit.removeprefix("hf."), str(tmp_path), local_files_only=True,
        layer=2
    )
    found = model(**given).last_hidden_state
    found.square().sum().backward()
    layers = (
        list(model.model.timm_model.blocks) if name == "timm"
        else find_layers(model.model, name)
    )
    reached = [
        any(value.grad is not None and value.grad.any()
            for value in layer.parameters()) for layer in layers
    ]
    assert reached == [True, True] + [False] * (len(layers) - 2)


@pytest.mark.parametrize("name", ["bert", "segformer", "sam"])
def test_moved_settings_keep_layer(tmp_path: Path, name: str) -> None:
    """
    公開のモデルの設定を写した定義を, 配布元の重みを読まずに組み立て, 後から重み
    を読んでも, 選んだ層の値が変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    name: str
        モデルの種類

    Returns
    ----------
    None
    """
    origin, moved = tmp_path / "origin", tmp_path / "moved"
    moved.mkdir()
    unit, whole, _, given = make_body(name)
    whole.save_pretrained(origin)
    spec = body_spec(unit, origin, given, 2)
    model = build_model(spec).eval()
    with torch.no_grad():
        expected = model(**given)
    assert save_hub_settings(spec, moved) == []
    origin.rename(tmp_path / "gone")
    rebuilt = build_model(
        spec, base_dir=moved, load_weights=False, pretrained=False
    ).eval()
    rebuilt.load_state_dict(model.state_dict())
    with torch.no_grad():
        assert torch.equal(rebuilt(**given), expected)


def test_channels_last_stages(tmp_path: Path) -> None:
    """
    途中の特徴もチャンネルを最後に置いて返すモデル (SAM 2 の画像の側) で, 途中の
    層も (バッチ, チャンネル, 高さ, 幅) に並べ替えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    if not hasattr(transformers, "Sam2HieraDetConfig"):
        pytest.skip("SAM 2 を読める版の transformers が無い")
    torch.manual_seed(0)
    source = transformers.AutoModel.from_config(
        transformers.Sam2HieraDetConfig(
            hidden_size=8, num_attention_heads=1, image_size=[128, 64],
            blocks_per_stage=[1, 1, 2, 1],
            embed_dim_per_stage=[8, 16, 32, 64],
            num_attention_heads_per_stage=[1, 2, 4, 8],
            window_positional_embedding_background_size=[2, 2],
            window_size_per_stage=[2, 2, 2, 2], global_attention_blocks=[3]
        )
    ).eval()
    source.save_pretrained(tmp_path)
    given = {"pixel_values": torch.rand(2, 3, 128, 64)}
    with torch.no_grad():
        hidden = source(**given, output_hidden_states=True).hidden_states
    found = run_body(
        body_spec("hf.AutoVisionModel", tmp_path, given, 2), given
    )
    assert found.shape == (2, 16, 16, 8)
    assert torch.allclose(found, hidden[2].permute(0, 3, 1, 2), atol=1e-6)


def test_pooler_only_with_last_layer(tmp_path: Path) -> None:
    """
    最後の層から作る pooler_output が, 途中の層を選ぶと値を持たず, 最後の層では
    今までと同じ値になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    unit, whole, _, given = make_body("bert")
    whole.save_pretrained(tmp_path)
    ports = ("last_hidden_state", "pooler_output")
    usual, last, middle = (
        run_body(body_spec(unit, tmp_path, given, layer, ports), given)
        for layer in (None, 3, 1)
    )
    assert torch.equal(last["pooler_output"], usual["pooler_output"])
    assert middle["pooler_output"] is None
    assert middle["last_hidden_state"].shape == (2, 5, 8)


@pytest.mark.parametrize("name, setting", [
    ("hubert", "layerdrop"), ("whisper", "encoder_layerdrop")
])
def test_learning_keeps_layer(
    tmp_path: Path, name: str, setting: str
) -> None:
    """
    学習の間に層をでたらめに飛ばすモデルでも, 選んだ層がいつも同じ層を指すこと
    と, layer を書かなければ配布元の設定のまま飛ばすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    name: str
        モデルの種類
    setting: str
        層を飛ばす割合の設定の名前

    Returns
    ----------
    None
    """
    unit, whole, _, given = make_body(name)
    for key in ("hidden_dropout", "attention_dropout", "activation_dropout",
                "feat_proj_dropout", "dropout"):
        if hasattr(whole.config, key):
            setattr(whole.config, key, 0.0)
    setattr(whole.config, setting, 0.9)
    whole.config.apply_spec_augment = False
    whole.save_pretrained(tmp_path)
    model = build_model(body_spec(unit, tmp_path, given, 2))
    with torch.no_grad():
        wanted = model.eval()(**given)
        model.train()
        found = [model(**given) for _ in range(8)]
    assert all(torch.allclose(item, wanted, atol=1e-6) for item in found)

    # layer を書かないモデルの設定は変えない
    usual = HuggingFaceModel(
        unit.removeprefix("hf."), str(tmp_path), local_files_only=True
    )
    assert getattr(usual.model.config, setting) == 0.9


def test_wrong_numbers_stop(tmp_path: Path) -> None:
    """
    層の数を超えた番号, 負の番号, 整数でない番号を断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    unit, whole, _, given = make_body("bert")
    whole.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="0 から 3 まで"):
        run_body(body_spec(unit, tmp_path, given, 4), given)
    for layer in (-1, 1.5, "1"):
        issues = validate(body_spec(unit, tmp_path, given, layer))
        assert [
            issue["location"] for issue in issues
            if issue["severity"] == "error"
        ] == ["params.layer"]
    with pytest.raises(ValueError, match="0 以上の番号"):
        HuggingFaceModel("AutoModel", str(tmp_path), layer=-1)


class NoLayers(nn.Module):
    def __init__(self, silent: bool):
        # 親クラスのコンストラクタを呼び出す
        super(NoLayers, self).__init__()

        # 引数を保存 (silent なら, 指定を黙って読み飛ばして最後の層だけを返す)
        self.config = transformers.BertConfig(**SIZES)
        if silent:
            self.forward = self.ignore

    def forward(self, input_ids: torch.Tensor) -> Any:
        """
        途中の層の出力を返すように指定する引数を受け取らない計算の関数

        Parameters
        ----------
        input_ids: torch.Tensor
            単語の番号

        Returns
        ----------
        outputs: Any
            最後の層だけの出力
        """
        outputs = transformers.modeling_outputs.BaseModelOutput(
            last_hidden_state=input_ids.float()[..., None]
        )

        return outputs

    def ignore(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
        """
        途中の層の出力を返すように指定する引数を読み飛ばす計算の関数

        Parameters
        ----------
        input_ids: torch.Tensor
            単語の番号
        **kwargs: Any
            残りの引数

        Returns
        ----------
        outputs: Any
            最後の層だけの出力
        """
        outputs = NoLayers.forward(self, input_ids)

        return outputs


@pytest.mark.parametrize("silent", [False, True])
def test_models_without_layers_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, silent: bool
) -> None:
    """
    途中の層の出力を返さないモデルでは, 最後の層を黙って返さずに断ることと,
    layer を書かなければ今までどおり使えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え
    silent: bool
        指定する引数を読み飛ばすモデルか

    Returns
    ----------
    None
    """
    monkeypatch.setattr(
        HuggingFaceModel, "read_model",
        lambda self, *args, **options: NoLayers(silent)
    )
    ids = torch.zeros(2, 5, dtype=torch.long)
    usual = HuggingFaceModel("AutoModel", str(tmp_path))
    assert usual(input_ids=ids).last_hidden_state.shape == (2, 5, 1)
    with pytest.raises(ValueError, match="途中の層の出力を返さない"):
        HuggingFaceModel("AutoModel", str(tmp_path), layer=1)(input_ids=ids)


def test_timm_without_layers_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    途中の特徴を返す関数を持たない timm のモデルを, 作るときに断ることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    source = save_timm(tmp_path)
    monkeypatch.delattr(
        type(source.timm_model), "forward_intermediates"
    )
    with pytest.raises(ValueError, match="途中の層の出力を返さない"):
        HuggingFaceModel(
            "AutoVisionModel", str(tmp_path), local_files_only=True, layer=1
        )


@pytest.mark.parametrize("name", ["bert", "hubert", "resnet"])
def test_first_call_inside_vmap(tmp_path: Path, name: str) -> None:
    """
    始めの呼び出しが torch.vmap の中でも, 番号を確かめて同じ値を返すことを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    name: str
        モデルの種類

    Returns
    ----------
    None
    """
    unit, whole, _, given = make_body(name)
    whole.save_pretrained(tmp_path)
    spec = body_spec(unit, tmp_path, given, 1)
    (key, value), = given.items()
    many = torch.stack([value, value.flip(0)])
    model = build_model(spec).eval()
    with torch.no_grad():
        # 古い版の transformers の BERT は, 元から torch.vmap の中で使えない
        try:
            torch.vmap(lambda item: whole(**{key: item})[0])(many)
        except RuntimeError:
            pytest.skip("このモデルは torch.vmap の中で使えない")
        found = torch.vmap(lambda item: model(**{key: item}))(many)
    wanted = run_body(spec, given)
    assert torch.allclose(found[0], wanted, atol=1e-5)
    assert torch.allclose(found[1], wanted.flip(0), atol=1e-5)


@pytest.mark.parametrize("name", ["hubert", "segformer", "sam3_vit", "timm"])
def test_exported_code_keeps_layer(tmp_path: Path, name: str) -> None:
    """
    書き出した Python のコードでも, 選んだ層の値になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    name: str
        モデルの種類

    Returns
    ----------
    None
    """
    if name == "timm":
        save_timm(tmp_path, "vit")
        unit, given = "hf.AutoVisionModel", {
            "pixel_values": torch.rand(2, 3, 32, 64)
        }
    else:
        unit, whole, _, given = make_body(name)
        whole.save_pretrained(tmp_path)
    spec = body_spec(unit, tmp_path, given, 1)
    scope: dict = {}
    exec(export_python(spec), scope)
    with torch.no_grad():
        again = scope["Model"]().eval()(**given)
    assert torch.equal(again, run_body(spec, given))


def test_image_features_layer(tmp_path: Path) -> None:
    """
    画像の特徴の部品が, 選んだ層の位置ごとの特徴を先頭の印を除いて返し, 画像全
    体の特徴もその層から作ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    _, whole, _, _ = make_body("dinov2")
    whole.save_pretrained(tmp_path)
    transformers.BitImageProcessor(
        size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32},
        image_mean=[0.0] * 3, image_std=[1.0] * 3
    ).save_pretrained(tmp_path)
    image = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        hidden = whole(image, output_hidden_states=True).hidden_states
    unit = get_unit("hf.ImageFeatures")
    options = {"model_name": str(tmp_path), "local_files_only": True}
    usual, last, middle = (
        unit.builder(**options, **more).eval()
        for more in ({}, {"layer": 3}, {"layer": 1})
    )
    assert list(usual.state_dict()) == list(middle.state_dict())
    with torch.no_grad():
        found = middle(image)
        for name, value in usual(image).items():
            assert torch.equal(last(image)[name], value)
    assert torch.allclose(found["features"], hidden[1][:, 1:], atol=1e-5)
    assert torch.allclose(found["summary"], hidden[1][:, 0], atol=1e-5)

    # 学習したときと違う大きさの画像でも, 番号の間違いは番号の文で断る
    wrong = unit.builder(**options, layer=9)
    with pytest.raises(LayerError, match="0 から 3 まで"):
        wrong(torch.rand(2, 3, 64, 64))


def test_audio_features_layer(tmp_path: Path) -> None:
    """
    音の特徴の部品が, 選んだ層の刻みごとの特徴と, その平均を返すことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    _, whole, _, given = make_body("hubert")
    whole.save_pretrained(tmp_path)
    transformers.Wav2Vec2FeatureExtractor(
        sampling_rate=8000, do_normalize=False
    ).save_pretrained(tmp_path)
    wave = given["input_values"]
    with torch.no_grad():
        hidden = whole(wave, output_hidden_states=True).hidden_states
    unit = get_unit("hf.AudioFeatures")
    options = {"model_name": str(tmp_path), "sampling_rate": 8000,
               "local_files_only": True}
    usual, last, middle = (
        unit.builder(**options, **more).eval()
        for more in ({}, {"layer": 3}, {"layer": 1})
    )
    with torch.no_grad():
        found = middle(wave)
        assert torch.equal(last(wave)["features"], usual(wave)["features"])
    assert torch.allclose(found["features"], hidden[1], atol=1e-5)
    assert torch.allclose(found["summary"], hidden[1].mean(1), atol=1e-5)

    # 0.1 秒より短い音でも, 番号の間違いは番号の文で断る
    assert wave.shape[1] < 800
    with pytest.raises(LayerError, match="0 から 3 まで"):
        unit.builder(**options, layer=9)(wave)


def test_layer_in_listing() -> None:
    """
    部品の一覧で, 特徴を出す部品だけが layer を任意の整数の引数として持つことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    listed = {
        unit["name"]: param for unit in describe_units()
        for param in unit["params"]
        if param["name"] == "layer" and unit["source"] == "transformers"
    }
    assert sorted(listed) == LAYERED
    for param in listed.values():
        assert (param["kind"], param["default"]) == ("int", None)
        assert param["minimum"] == 0 and not param["required"]
        assert "0 は最初の層に入る前" in param["description"]
