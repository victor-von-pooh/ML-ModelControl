# 公開のモデルの途中の層を選ぶ引数 (layer). ネットワークは使わず, 重みが乱数の
# 小さなモデルを保存して読む
from pathlib import Path
from typing import Any, Optional

import pytest
import torch
from torch import nn

from ml_modelcontrol import (
    build_model, describe_units, export_python, get_unit, infer, validate
)
from ml_modelcontrol.external import HuggingFaceModel

transformers = pytest.importorskip("transformers")

# 小さな Transformer の大きさ (層は 3 つ) と, 音のモデルの畳み込みの大きさ
SIZES = {"hidden_size": 8, "num_hidden_layers": 3, "num_attention_heads": 2,
         "intermediate_size": 16}
CONVS = {"conv_dim": (8, 8), "conv_stride": (5, 4), "conv_kernel": (10, 8),
         "num_feat_extract_layers": 2, "num_conv_pos_embeddings": 4,
         "num_conv_pos_embedding_groups": 2}

# layer を持つ部品
LAYERED = ["hf.AudioFeatures", "hf.AutoAudioModel", "hf.AutoModel",
           "hf.AutoVisionModel", "hf.ImageFeatures"]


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


@pytest.mark.parametrize("name", [
    "bert", "dinov2", "clip", "resnet", "swin", "hubert", "wav2vec2",
    "whisper"
])
def test_layers_match_official(tmp_path: Path, name: str) -> None:
    """
    0 が埋め込みの直後, n が n 番目の層の後の値になり, 形の推定も同じ形を返すこ
    とと, 最後の番号が layer を書かないときと同じ値になることを確かめる関数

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
    whole.save_pretrained(tmp_path)
    with torch.no_grad():
        official = side(**given, output_hidden_states=True)
    hidden = official.hidden_states
    for layer, wanted in enumerate(hidden[:-1]):
        spec = body_spec(unit, tmp_path, given, layer)
        assert torch.allclose(run_body(spec, given), wanted, atol=1e-6)
        shape = infer(spec)["outputs"]["last_hidden_state"]["shape"]
        assert shape == list(wanted.shape)

    # 最後の番号と, layer を書かないとき
    last = run_body(body_spec(unit, tmp_path, given, len(hidden) - 1), given)
    usual = run_body(body_spec(unit, tmp_path, given), given)
    assert torch.equal(last, usual)
    assert torch.allclose(usual, official.last_hidden_state, atol=1e-6)

    # 隣の層どうしは違う値 (乱数の重みの ResNet は, transformers の版によって始め
    # の段が入力をそのまま返すので除く)
    if name != "resnet" and hidden[0].shape == hidden[1].shape:
        assert not torch.allclose(hidden[0], hidden[1])


def test_last_number_is_after_final_norm() -> None:
    """
    途中の出力の並びの最後が最後の正規化の前にあるモデルでも, 最後の番号では正
    規化の後の値を返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    _, whole, _, given = make_body("dinov2")
    with torch.no_grad():
        official = whole(**given, output_hidden_states=True)
    assert not torch.allclose(
        official.hidden_states[-1], official.last_hidden_state
    )


def save_timm(folder: Path) -> Any:
    """
    チャンネルを最後に置いて返す, 小さな timm の Swin (2 段) を保存する関数

    Parameters
    ----------
    folder: Path
        保存先のディレクトリ

    Returns
    ----------
    model: Any
        保存したモデル (評価の状態)
    """
    pytest.importorskip("timm")
    if not hasattr(transformers, "TimmWrapperConfig"):
        pytest.skip("timm のモデルを読める版の transformers が無い")
    torch.manual_seed(0)
    model = transformers.AutoModel.from_config(transformers.TimmWrapperConfig(
        architecture="swin_tiny_patch4_window7_224", num_labels=0,
        model_args={"img_size": [32, 64], "window_size": 2, "embed_dim": 8,
                    "depths": [1, 1], "num_heads": [1, 2]}
    ))
    model.save_pretrained(folder)

    return model.eval()


def test_timm_counts_from_one(tmp_path: Path) -> None:
    """
    timm のモデルでは 1 が 1 つ目の段の後になり, どの段も (バッチ, チャンネル,
    高さ, 幅) で返すことと, 0 を断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    source = save_timm(tmp_path)
    given = {"pixel_values": torch.rand(2, 3, 32, 64)}
    with torch.no_grad():
        official = source(**given, output_hidden_states=True)
    unit = "hf.AutoVisionModel"
    found = run_body(body_spec(unit, tmp_path, given, 1), given)
    assert found.shape == (2, 8, 8, 16)
    assert torch.allclose(found, official.hidden_states[0], atol=1e-6)

    # 最後の段は, layer を書かないときと同じ並べ替えを通した値
    last = run_body(body_spec(unit, tmp_path, given, 2), given)
    assert last.shape == (2, 16, 4, 8)
    assert torch.equal(last, run_body(body_spec(unit, tmp_path, given), given))

    # 埋め込みの直後は返さないので 0 は選べない
    result = infer(body_spec(unit, tmp_path, given, 0))
    assert not result["ok"]
    assert "1 から 2 まで" in result["nodes"]["body"]["error"]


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
    層の数を超えた番号, 負の番号, 整数でない番号を, 使える範囲を伝えて断ることを
    確かめる関数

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
    result = infer(body_spec(unit, tmp_path, given, 4))
    assert not result["ok"]
    assert "0 から 3 まで" in result["nodes"]["body"]["error"]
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

        # 引数を保存 (silent なら, 頼まれても黙って最後の層だけを返す)
        self.config = transformers.BertConfig(**SIZES)
        if silent:
            self.forward = self.ignore

    def forward(self, input_ids: torch.Tensor) -> Any:
        """
        途中の出力を頼む引数を受け取らない計算の関数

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
        途中の出力を頼む引数を読み飛ばす計算の関数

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
        頼む引数を読み飛ばすモデルか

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


def test_exported_code_keeps_layer(tmp_path: Path) -> None:
    """
    書き出した Python のコードでも, 選んだ層の値になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    unit, whole, _, given = make_body("hubert")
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
