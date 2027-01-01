import warnings
from pathlib import Path
from typing import Any, Callable, Optional, Union

import pytest
import torch
from torch import nn

from ml_modelcontrol import (
    build_model, describe_units, export_python, get_unit, infer, validate
)
from ml_modelcontrol.libraries import has_module, import_quietly
from ml_modelcontrol.registry import (
    ParamSpec, PortSpec, UnitSpec, needs_module, needs_object, register
)
from test_core import make_spec

# ライブラリごとの部品の例 (部品, 引数, 入力ポート, 入力の形, 出力の形)
CASES = [
    ("torchvision", "tv.SqueezeExcitation",
     {"input_channels": 8, "squeeze_channels": 2}, "input", [2, 8, 4, 4],
     [2, 8, 4, 4]),
    ("torchvision", "tv.Model", {"name": "resnet18", "num_classes": 5},
     "x", [2, 3, 32, 32], [2, 5]),
    ("timm", "timm.Mlp", {"in_features": 8, "hidden_features": 16}, "x",
     [2, 5, 8], [2, 5, 8]),
    ("timm", "timm.Model", {"model_name": "resnet18", "num_classes": 3},
     "x", [2, 3, 32, 32], [2, 3]),
    ("torchaudio", "audio.MelSpectrogram",
     {"sample_rate": 16000, "n_mels": 32}, "waveform", [2, 1600],
     [2, 32, 9]),
    ("einops", "einops.Rearrange", {"pattern": "b c h w -> b (h w) c"},
     "input", [2, 3, 4, 4], [2, 16, 3]),
    ("einops", "einops.Rearrange",
     {"pattern": "b c (h p) (w q) -> b (h w) (p q c)", "p": 2, "q": 2},
     "input", [2, 3, 4, 4], [2, 4, 12]),
    ("einops", "einops.Reduce",
     {"pattern": "b c h w -> b c", "reduction": "max"}, "input",
     [2, 3, 4, 4], [2, 3]),
    ("kornia", "kornia.Normalize",
     {"mean": [0.5, 0.5, 0.5], "std": [0.2, 0.2, 0.2]}, "input",
     [2, 3, 8, 8], [2, 3, 8, 8]),
    ("monai", "monai.UNet",
     {"spatial_dims": 2, "in_channels": 1, "out_channels": 2,
      "channels": [4, 8], "strides": [2]}, "x", [1, 1, 16, 16],
     [1, 2, 16, 16]),
    ("segmentation_models_pytorch", "smp.Unet",
     {"encoder_name": "resnet18", "encoder_weights": None,
      "encoder_depth": 3,
      "decoder_channels": [16, 8, 4], "classes": 3}, "x", [1, 3, 32, 32],
     [1, 3, 32, 32])
]


def one_node_spec(
    unit: str, params: dict, port: str, shape: list
) -> dict:
    """
    1 つの部品だけのモデルの定義を作る関数

    Parameters
    ----------
    unit: str
        部品の名前
    params: dict
        部品の引数
    port: str
        入力をつなぐポートの名前
    shape: list
        入力の例の形

    Returns
    ----------
    spec: dict
        モデルの定義
    """
    spec = make_spec(f"""
inputs:
  x: {{shape: {shape}}}
nodes:
  n:
    unit: {unit}
    inputs: {{{port}: x}}
outputs:
  y: n
""")
    spec["nodes"]["n"]["params"] = params

    return spec


@pytest.mark.parametrize(
    ("package", "unit", "params", "port", "shape", "expected"), CASES,
    ids=[f"{case[1]}-{index}" for index, case in enumerate(CASES)]
)
def test_library_units(
    package: str, unit: str, params: dict, port: str, shape: list,
    expected: list
) -> None:
    """
    外部のライブラリの部品で, 形を推定し, 書き出したコードも組み立てた
    モデルと同じ出力になることを確かめる関数

    Parameters
    ----------
    package: str
        ライブラリの名前
    unit: str
        部品の名前
    params: dict
        部品の引数
    port: str
        入力をつなぐポートの名前
    shape: list
        入力の例の形
    expected: list
        出力の形

    Returns
    ----------
    None
    """
    # ライブラリが無い場合は, 入れ方の案内付きの使えない部品
    if not has_module(package):
        spec = get_unit(unit)
        assert not spec.available
        assert "pip install" in spec.reason
        pytest.skip(f"{package} が入っていません")

    # 形の推定
    spec = one_node_spec(unit, params, port, shape)
    assert [
        issue for issue in validate(spec) if issue["severity"] == "error"
    ] == []
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["y"]["shape"] == expected

    # 書き出したコードも同じ state_dict のキーと出力
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        built = build_model(spec, seed=0).eval()
        namespace: dict = {}
        exec(compile(export_python(spec), "<exported>", "exec"), namespace)
        exported = namespace["Model"]().eval()
    assert list(exported.state_dict()) == list(built.state_dict())
    exported.load_state_dict(built.state_dict())
    x = torch.randn(*shape)
    # 出力が 1 つのモデルはテンソルをそのまま返す
    with torch.no_grad():
        assert torch.allclose(built(x), exported(x))


def test_library_listing() -> None:
    """
    名前で作るモデルの候補と, 書き出しの別名と, 重みを読まない値を確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 名前で作るモデルの, 名前の候補 (ライブラリが入っている場合)
    units = {unit["name"]: unit for unit in describe_units()}
    for name, key, package in (
        ("tv.Model", "name", "torchvision"),
        ("timm.Model", "model_name", "timm")
    ):
        params = {param["name"]: param for param in units[name]["params"]}
        if has_module(package):
            assert "resnet18" in params[key]["suggestions"]
        assert "offline" not in units[name]
    assert get_unit("tv.Model").offline == {
        "weights": None, "weights_backbone": None
    }
    assert get_unit("hf.AutoModel").offline == {"pretrained": False}

    # 違うライブラリのクラスの, 別名のモジュールからの読み込み
    if has_module("torchvision"):
        unit = get_unit("tv.DeformConv2d")
        assert unit.code_name == "tv_ops.DeformConv2d"
        assert unit.code_import == "from torchvision import ops as tv_ops"
    if has_module("segmentation_models_pytorch"):
        assert get_unit("smp.Unet").offline == {"encoder_weights": None}

    # 読み込めないモジュールは理由を返す
    module, reason = import_quietly("no_such_library_for_test.layers")
    assert module is None
    assert "no_such_library_for_test" in reason


def test_offline_values_in_infer() -> None:
    """
    形の推定では, 学習済みの重みを読む引数を読まない値に置き換え, 組み立て
    では書いた値のまま使うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 重みを読む指定で作ると失敗する部品
    class Pretrained(nn.Module):
        def __init__(self, pretrained: bool = True):
            # 親クラスのコンストラクタを呼び出す
            super(Pretrained, self).__init__()
            if pretrained:
                raise RuntimeError("重みを読もうとしました")
            self.fc = nn.Linear(4, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            全結合の層に通す関数

            Parameters
            ----------
            x: torch.Tensor
                入力

            Returns
            ----------
            y: torch.Tensor
                出力
            """
            y = self.fc(x)

            return y

    register(UnitSpec(
        name="test.Pretrained", category="test", source="custom",
        params=[ParamSpec("pretrained", "bool", True)],
        inputs=[PortSpec("x")], outputs=[PortSpec("out")],
        builder=lambda **values: Pretrained(**values),
        offline={"pretrained": False}
    ))

    # 書いていない場合も書いた場合も, 推定では読まない値
    for params in ({}, {"pretrained": True}):
        spec = one_node_spec("test.Pretrained", params, "x", [3, 4])
        result = infer(spec)
        assert result["ok"], result
        assert result["outputs"]["y"]["shape"] == [3, 2]
    with pytest.raises(Exception, match="重みを読もうとしました"):
        build_model(one_node_spec("test.Pretrained", {}, "x", [3, 4]))


def test_needs_object() -> None:
    """
    テンソルか値のどちらでも渡せる引数は, 定義から作れるものとすることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 値の選択肢を含む Union は渡せる値, 部品とテンソルだけは渡せない値
    assert not needs_object(Union[torch.Tensor, tuple[float, float]])
    assert not needs_object(Union[float, torch.Tensor])
    assert needs_object(torch.Tensor)
    assert needs_object(nn.Module)
    assert needs_object(Optional[torch.Tensor])
    assert not needs_object("tuple[float, float] | torch.Tensor")
    assert needs_object("torch.Tensor")

    class Block(nn.Module):
        def __init__(
            self, scale: "Union[float, torch.Tensor]", inner: nn.Module
        ):
            # 親クラスのコンストラクタを呼び出す
            super(Block, self).__init__()

    # 部品だけを受け取る引数は定義に部品と引数を書けるので作れるもの,
    # 関数かテンソルだけを受け取る引数のクラスは作れないもの
    assert not needs_module(Block)

    class Gate(nn.Module):
        def __init__(self, fn: Callable, mask: torch.Tensor):
            # 親クラスのコンストラクタを呼び出す
            super(Gate, self).__init__()

    assert needs_module(Gate)


def test_huggingface_image_units(tmp_path: Path) -> None:
    """
    手元に保存した小さな ViT を画像の分類の部品として読み込み, 形を推定
    できることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 小さな ViT を保存し, ネットワークを使わずに読み込む定義
    transformers = pytest.importorskip("transformers")
    config = transformers.ViTConfig(
        image_size=16, patch_size=8, hidden_size=8, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=16
    )
    transformers.ViTModel(config).save_pretrained(tmp_path)
    spec = make_spec(f"""
inputs:
  image: {{shape: [2, 3, 16, 16]}}
nodes:
  vit:
    unit: hf.AutoModelForImageClassification
    params: {{model_name: "{tmp_path}", local_files_only: true,
             num_labels: 4}}
    inputs: {{pixel_values: image}}
  body:
    unit: hf.AutoVisionModel
    params: {{model_name: "{tmp_path}", local_files_only: true}}
    inputs: {{pixel_values: image}}
outputs:
  logits: "vit:logits"
  hidden: "body:last_hidden_state"
""")
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["logits"]["shape"] == [2, 4]
    assert result["outputs"]["hidden"]["shape"] == [2, 5, 8]


def test_huggingface_vision_body(tmp_path: Path) -> None:
    """
    画像のモデルの本体の部品が, 画像と文を比べるモデル (CLIP) では画像の側
    だけを残し, チャンネルを最後に置くモデル (timm の Swin) の特徴を (バッチ,
    チャンネル, 高さ, 幅) に並べ替えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 小さな CLIP の保存と, 画像だけをつないだ定義
    transformers = pytest.importorskip("transformers")
    sizes = {"hidden_size": 8, "intermediate_size": 16,
             "num_hidden_layers": 1, "num_attention_heads": 2}
    clip = transformers.CLIPModel(transformers.CLIPConfig(
        text_config={**sizes, "vocab_size": 20, "bos_token_id": 1,
                     "eos_token_id": 2, "pad_token_id": 0},
        vision_config={**sizes, "image_size": 16, "patch_size": 8},
        projection_dim=4
    ))
    clip.save_pretrained(tmp_path / "clip")
    spec = make_spec(f"""
inputs:
  image: {{shape: [2, 3, 16, 16]}}
nodes:
  body:
    unit: hf.AutoVisionModel
    params: {{model_name: "{tmp_path / 'clip'}", local_files_only: true}}
    inputs: {{pixel_values: image}}
outputs:
  hidden: "body:last_hidden_state"
""")
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["hidden"]["shape"] == [2, 5, 8]

    # 文の側の重みが無いことと, 値が保存した CLIP の画像の側と同じことの確認
    model = build_model(spec, seed=0).eval()
    assert not [key for key in model.state_dict() if "text" in key]
    image = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        expected = clip.eval().vision_model(pixel_values=image)
        actual = model(image=image)
    assert torch.allclose(expected.last_hidden_state, actual)

    # チャンネルを最後に置いて出す timm の Swin. 画像の高さと幅を変え,
    # 並べ替えの向きも確認
    pytest.importorskip("timm")
    config = transformers.TimmWrapperConfig(
        architecture="swin_tiny_patch4_window7_224", num_labels=0,
        model_args={"img_size": [32, 64], "window_size": 2, "embed_dim": 8,
                    "depths": [1, 1], "num_heads": [1, 2]}
    )
    swin = transformers.AutoModel.from_config(config).eval()
    swin.save_pretrained(tmp_path / "swin")
    spec["nodes"]["body"]["params"]["model_name"] = str(tmp_path / "swin")
    spec["inputs"]["image"]["shape"] = [2, 3, 32, 64]
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["hidden"]["shape"] == [2, 16, 4, 8]
    model = build_model(spec, seed=0).eval()
    image = torch.randn(2, 3, 32, 64)
    with torch.no_grad():
        expected = swin(pixel_values=image).last_hidden_state
        actual = model(image=image)
    assert expected.shape == (2, 4, 8, 16)
    assert torch.allclose(expected.permute(0, 3, 1, 2), actual)


@pytest.mark.parametrize("kind", ["hiera", "sam2", "edgetam"])
def test_huggingface_vision_channels_last(tmp_path: Path, kind: str) -> None:
    """
    画像のモデルの本体の部品が, 特徴を (バッチ, 高さ, 幅, チャンネル) の並びで
    出す transformers のモデル (SAM 2 と EdgeTAM の画像の側) の特徴を,
    (バッチ, チャンネル, 高さ, 幅) に並べ替えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    kind: str
        モデルの種類 (hiera は SAM 2 の画像の側の本体だけ, sam2 と edgetam は
        その後ろの層も持つもの)

    Returns
    ----------
    None
    """
    # 重みが乱数の小さなモデル
    transformers = pytest.importorskip("transformers")
    if kind == "edgetam":
        pytest.importorskip("timm")
        width = 384
        config = transformers.EdgeTamVisionConfig(
            backbone_config=transformers.TimmWrapperConfig(
                architecture="repvit_m1",
                model_args={"features_only": True,
                            "out_indices": [0, 1, 2, 3]}
            ),
            fpn_hidden_size=16
        )
    else:
        width = 32
        config = transformers.Sam2HieraDetConfig(
            hidden_size=8, image_size=[64, 96], blocks_per_stage=[1] * 4,
            embed_dim_per_stage=[8, 16, 24, width],
            num_attention_heads_per_stage=[1, 2, 2, 4],
            window_size_per_stage=[4] * 4, global_attention_blocks=[],
            window_positional_embedding_background_size=[4, 4]
        )
    if kind == "sam2":
        config = transformers.Sam2VisionConfig(
            backbone_config=config, backbone_channel_list=[width, 24, 16, 8],
            fpn_hidden_size=16
        )
    source = transformers.AutoModel.from_config(config).eval()
    source.save_pretrained(tmp_path)

    # 画像の高さと幅を変え, 並べ替えの向きも確認
    spec = make_spec(f"""
inputs:
  image: {{shape: [2, 3, 64, 96]}}
nodes:
  body:
    unit: hf.AutoVisionModel
    params: {{model_name: "{tmp_path}", local_files_only: true}}
    inputs: {{pixel_values: image}}
outputs:
  hidden: "body:last_hidden_state"
""")
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["hidden"]["shape"] == [2, width, 2, 3]
    model = build_model(spec, seed=0).eval()
    image = torch.randn(2, 3, 64, 96)
    with torch.no_grad():
        expected = source(pixel_values=image).last_hidden_state
        actual = model(image=image)
    assert expected.shape == (2, 2, 3, width)
    assert torch.allclose(expected.permute(0, 3, 1, 2), actual)


def save_audio_models(transformers: Any, root: Path) -> tuple[Path, Path]:
    """
    小さな Whisper と wav2vec 2.0 を手元に保存する関数

    Parameters
    ----------
    transformers: Any
        transformers のモジュール
    root: Path
        保存する親のディレクトリ

    Returns
    ----------
    paths: tuple[Path, Path]
        Whisper (エンコーダーとデコーダーを持つ形) と wav2vec 2.0 (本体だけ) の保存先
    """
    # Whisper は文字起こしの形 (エンコーダーとデコーダー) で保存. 入力の
    # フレームの数は max_source_positions の 2 倍
    whisper = root / "whisper"
    config = transformers.WhisperConfig(
        d_model=8, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=16, decoder_ffn_dim=16, num_mel_bins=4,
        max_source_positions=6, max_target_positions=6, vocab_size=20,
        pad_token_id=1, bos_token_id=2, eos_token_id=3,
        decoder_start_token_id=2
    )
    transformers.WhisperForConditionalGeneration(config).save_pretrained(
        whisper
    )

    # wav2vec 2.0 は事前学習の本体 (分類の頭が無い) で保存
    wav2vec = root / "wav2vec"
    config = transformers.Wav2Vec2Config(
        hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=16, conv_dim=(4, 4), conv_stride=(5, 2),
        conv_kernel=(10, 3), num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2, classifier_proj_size=4
    )
    transformers.Wav2Vec2Model(config).save_pretrained(wav2vec)
    paths = (whisper, wav2vec)

    return paths


def test_huggingface_audio_units(tmp_path: Path) -> None:
    """
    手元に保存した小さな Whisper と wav2vec 2.0 を音声の部品として読み込み,
    形を推定でき, 入力の名前の誤りを分かる文で止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # Whisper の本体はエンコーダーだけを残し, 分類はロジットを出す
    transformers = pytest.importorskip("transformers")
    whisper, wav2vec = save_audio_models(transformers, tmp_path)
    spec = make_spec(f"""
inputs:
  input_features: {{shape: [2, 4, 12]}}
nodes:
  body:
    unit: hf.AutoAudioModel
    params: {{model_name: "{whisper}", local_files_only: true}}
    inputs: {{input_features: input_features}}
  cls:
    unit: hf.AutoModelForAudioClassification
    params: {{model_name: "{whisper}", local_files_only: true,
             num_labels: 3}}
    inputs: {{input_features: input_features}}
outputs:
  hidden: "body:last_hidden_state"
  logits: "cls:logits"
""")
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["hidden"]["shape"] == [2, 6, 8]
    assert result["outputs"]["logits"]["shape"] == [2, 3]
    model = build_model(spec, seed=0)
    assert not [
        key for key in model.state_dict()
        if key.startswith("nodes.body.") and "decoder" in key
    ]

    # 書き出したコードも, エンコーダーだけを残して同じ値を出す
    namespace: dict = {}
    exec(compile(export_python(spec), "<exported>", "exec"), namespace)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exported = namespace["Model"]().eval()
    exported.load_state_dict(model.state_dict())
    features = torch.randn(2, 4, 12)
    with torch.no_grad():
        expected = model.eval()(input_features=features)
        actual = exported(input_features=features)
    assert torch.allclose(expected["hidden"], actual["hidden"])
    assert torch.allclose(expected["logits"], actual["logits"])

    # wav2vec 2.0 は波形とマスクを受け取り, 分類の頭は新しく作る
    spec = make_spec(f"""
inputs:
  input_values: {{shape: [2, 400]}}
  attention_mask: {{shape: [2, 400], dtype: int64, fill: ones}}
nodes:
  cls:
    unit: hf.AutoModelForAudioClassification
    params: {{model_name: "{wav2vec}", local_files_only: true,
             num_labels: 5}}
    inputs: {{input_values: input_values, attention_mask: attention_mask}}
outputs:
  logits: "cls:logits"
""")
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["logits"]["shape"] == [2, 5]

    # 受け取る名前と違う入力と, 入力の無いノードはそのノードのエラー
    spec["inputs"] = {"input_features": {"shape": [2, 4, 12]}}
    spec["nodes"]["cls"]["inputs"] = {"input_features": "input_features"}
    result = infer(spec)
    assert result["nodes"]["cls"]["status"] == "error"
    assert "input_values で受け取ります" in result["nodes"]["cls"]["error"]
    assert "input_features がつながっています" in (
        result["nodes"]["cls"]["error"]
    )
    spec["inputs"] = {"mask": {"shape": [2, 400], "dtype": "int64"}}
    spec["nodes"]["cls"]["inputs"] = {"attention_mask": "mask"}
    result = infer(spec)
    assert "どちらもつながっていません" in result["nodes"]["cls"]["error"]

    # 文の部品で音声のモデルを読むと, 音声の部品を使うよう案内
    spec["nodes"]["cls"] = {
        "unit": "hf.AutoModel",
        "params": {"model_name": str(wav2vec), "local_files_only": True},
        "inputs": {"input_ids": "mask"}
    }
    result = infer(spec)
    error = result["nodes"]["cls"]["error"]
    assert "hf.AutoAudioModel" in error
    assert "hf.AutoModelForAudioClassification" in error


def test_huggingface_audio_registry() -> None:
    """
    音声の Hugging Face の部品が, 省略できる 2 つの入力のポートと分類の
    引数を持ち, transformers が無い環境でも理由付きで一覧に出ることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 入力のポートは ML-EDA が書き出す配列と同じ名前で, どれも省略できる
    for name in ["hf.AutoAudioModel", "hf.AutoModelForAudioClassification"]:
        unit = get_unit(name)
        assert [port.name for port in unit.inputs] == [
            "input_values", "input_features", "attention_mask"
        ]
        assert all(port.optional for port in unit.inputs)
        assert unit.offline == {"pretrained": False}
        assert "trust_remote_code" not in [
            param.name for param in unit.params
        ]
        if not has_module("transformers"):
            assert not unit.available
            assert "pip install -e \".[huggingface]\"" in unit.reason
    params = {
        param.name
        for param in get_unit("hf.AutoModelForAudioClassification").params
    }
    assert {"num_labels", "ignore_mismatched_sizes", "revision"} <= params
    assert "num_labels" not in {
        param.name for param in get_unit("hf.AutoAudioModel").params
    }
    assert [
        port.name for port in get_unit("hf.AutoAudioModel").outputs
    ] == ["last_hidden_state"]


def test_huggingface_audio_frames_registry() -> None:
    """
    刻みごとに分類する音声の部品が, 音声の部品と同じ入力のポートと分類の
    引数を持ち, 時間の刻みごとのクラスのロジットを出すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 文の側の入力は無く, クラスの数と頭を作り直すかの引数を持つ
    unit = get_unit("hf.AutoModelForAudioFrameClassification")
    assert [(port.name, port.optional) for port in unit.inputs] == [
        ("input_values", True), ("input_features", True),
        ("attention_mask", True),
    ]
    assert [port.name for port in unit.outputs] == ["logits"]
    assert "(バッチ, 刻み, num_labels)" in unit.outputs[0].description
    params = {param.name: param for param in unit.params}
    assert {"num_labels", "ignore_mismatched_sizes", "revision"} <= set(
        params
    )
    assert params["num_labels"].minimum == 1
    assert unit.offline == {"pretrained": False}
    if not has_module("transformers"):
        assert not unit.available


def test_huggingface_audio_frames_unit(tmp_path: Path) -> None:
    """
    手元に保存した頭の無い小さな wav2vec 2.0 を刻みごとに分類する部品で
    読み, 頭を新しく作って (バッチ, 刻み, クラス) のロジットを出すことを
    確かめる関数

    頭の無い学習済みのモデル (wav2vec2-base など) に頭を新しく作る使い方が
    主になるので, 本体の重みは保存したものを読み, 頭だけが新しいことも
    確かめる. 刻みごとの分類の頭を持つ保存したモデルは, クラスの数を変える
    ときに ignore_mismatched_sizes で頭を作り直す

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 本体だけの wav2vec 2.0 を 3 クラスの刻みごとの分類で読む
    transformers = pytest.importorskip("transformers")
    from ml_modelcontrol.model import NodeBuildError
    whisper, wav2vec = save_audio_models(transformers, tmp_path)
    spec = make_spec(f"""
inputs:
  input_values: {{shape: [2, 400]}}
  attention_mask: {{shape: [2, 400], dtype: int64, fill: ones}}
nodes:
  frames:
    unit: hf.AutoModelForAudioFrameClassification
    params: {{model_name: "{wav2vec}", local_files_only: true,
             num_labels: 3}}
    inputs: {{input_values: input_values, attention_mask: attention_mask}}
outputs:
  logits: "frames:logits"
""")

    # 400 の標本は 2 つの畳み込みで 39 の刻みになり, 刻みごとに 3 クラス
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["logits"]["shape"] == [2, 39, 3]

    # 本体の重みは保存したもの, 頭 (classifier) は新しく作った (隠れ層 8
    # から 3 クラス)
    model = build_model(spec, seed=0).eval()
    state = model.state_dict()
    assert state["nodes.frames.model.classifier.weight"].shape == (3, 8)
    saved = transformers.Wav2Vec2Model.from_pretrained(wav2vec).state_dict()
    for key, value in saved.items():
        assert torch.equal(state[f"nodes.frames.model.wav2vec2.{key}"], value)
    values = torch.randn(2, 400)
    mask = torch.ones(2, 400, dtype=torch.int64)
    with torch.no_grad():
        mine = model(input_values=values, attention_mask=mask)
    assert mine.shape == (2, 39, 3)

    # 書き出したコードも同じロジットを出す
    namespace: dict = {}
    exec(compile(export_python(spec), "<exported>", "exec"), namespace)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exported = namespace["Model"]().eval()
    exported.load_state_dict(model.state_dict())
    with torch.no_grad():
        actual = exported(input_values=values, attention_mask=mask)
    assert torch.allclose(mine, actual, atol=1e-5)

    # 刻みごとの分類の頭を持つモデルでクラスの数を変えるときは,
    # ignore_mismatched_sizes で頭を作り直す (無ければ組み立てで止まる.
    # 形の推定は設定だけから作るので止まらない)
    framed = tmp_path / "framed"
    transformers.Wav2Vec2ForAudioFrameClassification.from_pretrained(
        wav2vec, num_labels=3
    ).save_pretrained(framed)
    spec["nodes"]["frames"]["params"] = {
        "model_name": str(framed), "local_files_only": True, "num_labels": 5
    }
    with pytest.raises(NodeBuildError, match="ignore_mismatched_sizes"):
        build_model(spec, seed=0)
    spec["nodes"]["frames"]["params"]["ignore_mismatched_sizes"] = True
    model = build_model(spec, seed=0).eval()
    with torch.no_grad():
        logits = model(input_values=values, attention_mask=mask)
    assert logits.shape == (2, 39, 5)

    # 受け取る名前と違う入力はノードのエラー
    spec["inputs"] = {"input_features": {"shape": [2, 4, 12]}}
    spec["nodes"]["frames"]["inputs"] = {"input_features": "input_features"}
    result = infer(spec)
    assert result["nodes"]["frames"]["status"] == "error"
    assert "input_values で受け取ります" in (
        result["nodes"]["frames"]["error"]
    )

    # 刻みごとの分類の形を持たないモデル (Whisper) はノードのエラー
    spec["nodes"]["frames"]["params"] = {
        "model_name": str(whisper), "local_files_only": True, "num_labels": 3
    }
    result = infer(spec)
    assert result["nodes"]["frames"]["status"] == "error"

    # 文の部品で読むと, 刻みごとに分類する部品も案内する
    spec["inputs"] = {"mask": {"shape": [2, 400], "dtype": "int64"}}
    spec["nodes"]["frames"] = {
        "unit": "hf.AutoModel",
        "params": {"model_name": str(wav2vec), "local_files_only": True},
        "inputs": {"input_ids": "mask"}
    }
    result = infer(spec)
    assert "hf.AutoModelForAudioFrameClassification" in (
        result["nodes"]["frames"]["error"]
    )


def test_huggingface_speech_seq2seq_registry() -> None:
    """
    音声から文への部品が, 音声の入力に文の側の入力を足したポートを持ち,
    語彙ごとのロジットを出すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    unit = get_unit("hf.AutoModelForSpeechSeq2Seq")
    assert [(port.name, port.optional) for port in unit.inputs] == [
        ("input_values", True), ("input_features", True),
        ("attention_mask", True), ("decoder_input_ids", False),
        ("decoder_attention_mask", True),
    ]
    assert [port.name for port in unit.outputs] == ["logits"]
    assert "num_labels" not in {param.name for param in unit.params}
    assert unit.offline == {"pretrained": False}
    if not has_module("transformers"):
        assert not unit.available


def test_huggingface_ctc_registry() -> None:
    """
    CTC の文字起こしの部品が, 音声の部品と同じ入力のポートだけを持ち, 時間
    の刻みごとの語彙のロジットを出すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 文の側の入力は無く, 分類の引数も持たない
    unit = get_unit("hf.AutoModelForCTC")
    assert [(port.name, port.optional) for port in unit.inputs] == [
        ("input_values", True), ("input_features", True),
        ("attention_mask", True),
    ]
    assert [port.name for port in unit.outputs] == ["logits"]
    assert "num_labels" not in {param.name for param in unit.params}
    assert unit.offline == {"pretrained": False}
    if not has_module("transformers"):
        assert not unit.available


def test_huggingface_ctc_unit(tmp_path: Path) -> None:
    """
    手元に保存した小さな Wav2Vec2ForCTC を CTC の部品として読み, 1 バッチ
    で (バッチ, 刻み, 語彙) のロジットを出し, 入力の名前の誤りを分かる文で
    止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 語彙 12 の小さな CTC のモデルを保存 (詰め物の番号 0 が空白)
    transformers = pytest.importorskip("transformers")
    config = transformers.Wav2Vec2Config(
        hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=16, conv_dim=(4, 4), conv_stride=(5, 2),
        conv_kernel=(10, 3), num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2, vocab_size=12, pad_token_id=0
    )
    transformers.Wav2Vec2ForCTC(config).save_pretrained(tmp_path)
    spec = make_spec(f"""
inputs:
  input_values: {{shape: [2, 400]}}
  attention_mask: {{shape: [2, 400], dtype: int64, fill: ones}}
nodes:
  ctc:
    unit: hf.AutoModelForCTC
    params: {{model_name: "{tmp_path}", local_files_only: true}}
    inputs: {{input_values: input_values, attention_mask: attention_mask}}
outputs:
  logits: "ctc:logits"
""")

    # 400 の標本は 2 つの畳み込みで 39 の刻みになる
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["logits"]["shape"] == [2, 39, 12]

    # 組み立てたモデルは学習済みのモデルの頭をそのまま使う (直接呼んだときと
    # 同じロジット)
    model = build_model(spec, seed=0).eval()
    direct = transformers.Wav2Vec2ForCTC.from_pretrained(tmp_path).eval()
    values = torch.randn(2, 400)
    mask = torch.ones(2, 400, dtype=torch.int64)
    with torch.no_grad():
        mine = model(input_values=values, attention_mask=mask)
        theirs = direct(input_values=values, attention_mask=mask).logits
    assert mine.shape == (2, 39, 12)
    assert torch.allclose(mine, theirs, atol=1e-5)

    # 書き出したコードも同じロジットを出す
    namespace: dict = {}
    exec(compile(export_python(spec), "<exported>", "exec"), namespace)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exported = namespace["Model"]().eval()
    exported.load_state_dict(model.state_dict())
    with torch.no_grad():
        actual = exported(input_values=values, attention_mask=mask)
    assert torch.allclose(mine, actual, atol=1e-5)

    # 受け取る名前と違う入力はノードのエラー
    spec["inputs"] = {"input_features": {"shape": [2, 4, 12]}}
    spec["nodes"]["ctc"]["inputs"] = {"input_features": "input_features"}
    result = infer(spec)
    assert result["nodes"]["ctc"]["status"] == "error"
    assert "input_values で受け取ります" in result["nodes"]["ctc"]["error"]

    # 文の部品で読むと, CTC の部品も案内する
    spec["inputs"] = {"mask": {"shape": [2, 400], "dtype": "int64"}}
    spec["nodes"]["ctc"] = {
        "unit": "hf.AutoModel",
        "params": {"model_name": str(tmp_path), "local_files_only": True},
        "inputs": {"input_ids": "mask"}
    }
    result = infer(spec)
    assert "hf.AutoModelForCTC" in result["nodes"]["ctc"]["error"]


def test_huggingface_ctc_legacy_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    古い形式の重みしか無い CTC のモデルも, キャッシュにある変換した
    safetensors で読み直せることを確かめる関数

    CTC のモデルには generation_config.json が無いので, 設定のファイルが
    config.json だけでも読めることを見る

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        transformers の読み込み, Hub の問い合わせ, キャッシュの場所を
        差し替えるもの

    Returns
    ----------
    None
    """
    import pickle

    transformers = pytest.importorskip("transformers")
    hub = pytest.importorskip("huggingface_hub")
    constants = pytest.importorskip("huggingface_hub.constants")
    from ml_modelcontrol.external import HuggingFaceModel

    # main に設定だけ, 変換の PR (refs/pr/3) に重みを置いたキャッシュ
    saved = tmp_path / "saved"
    config = transformers.Wav2Vec2Config(
        hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=16, conv_dim=(4, 4), conv_stride=(5, 2),
        conv_kernel=(10, 3), num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2, vocab_size=12, pad_token_id=0
    )
    transformers.Wav2Vec2ForCTC(config).save_pretrained(saved)
    cache = tmp_path / "hub"
    repo = cache / "models--org--old-ctc"
    places = [
        ("main", "a" * 40, "config.json"),
        ("refs/pr/3", "3" * 40, "model.safetensors")
    ]
    for revision, commit, file in places:
        (repo / "refs" / revision).parent.mkdir(parents=True, exist_ok=True)
        (repo / "refs" / revision).write_text(commit)
        (repo / "snapshots" / commit).mkdir(parents=True)
        (repo / "snapshots" / commit / file).write_bytes(
            (saved / file).read_bytes()
        )
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)

    # Hub の名前で読むと古い形式のエラーで止まる
    original = transformers.AutoModelForCTC.from_pretrained

    def legacy(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "org/old-ctc":
            raise pickle.UnpicklingError("not in the zipfile format")
        return original(name, *args, **kwargs)

    def network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ネットワークを使った")

    monkeypatch.setattr(
        transformers.AutoModelForCTC, "from_pretrained", legacy
    )
    for name in ("HfApi", "get_repo_discussions", "hf_hub_download"):
        monkeypatch.setattr(hub, name, network)

    # 変換した重みで読み直し, 学習済みの頭のまま (バッチ, 刻み, 語彙) を出す
    model = HuggingFaceModel(
        "AutoModelForCTC", "org/old-ctc", local_files_only=True
    ).eval()
    assert model.weights_file == str(
        (repo / "snapshots" / ("3" * 40) / "model.safetensors").resolve()
    )
    assert model.model.config._name_or_path == "org/old-ctc"
    direct = transformers.Wav2Vec2ForCTC.from_pretrained(saved).eval()
    values = torch.randn(2, 400)
    with torch.no_grad():
        mine = model(input_values=values).logits
        theirs = direct(input_values=values).logits
    assert mine.shape == (2, 39, 12)
    assert torch.allclose(mine, theirs, atol=1e-5)


def test_huggingface_image_seq2seq_registry() -> None:
    """
    画像から文への部品が, 画像に文の側の入力を足したポートを持ち, 語彙
    ごとのロジットを出すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    unit = get_unit("hf.AutoModelForImageTextToText")
    assert [(port.name, port.optional) for port in unit.inputs] == [
        ("pixel_values", False), ("decoder_input_ids", False),
        ("decoder_attention_mask", True),
    ]
    assert [port.name for port in unit.outputs] == ["logits"]
    assert "num_labels" not in {param.name for param in unit.params}
    assert unit.offline == {"pretrained": False}
    if not has_module("transformers"):
        assert not unit.available


def legacy_cache(tmp_path: Path, numbers: tuple) -> tuple:
    """
    main に設定だけ, 変換の PR (refs/pr/番号) に重みを置いた Hub のキャッシュ
    を作る関数 (層を 1 つにした Marian を使う)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    numbers: tuple
        重みを置く PR の番号

    Returns
    ----------
    found: tuple
        キャッシュのディレクトリ, モデルの保存場所, 保存した Marian の
        ディレクトリ
    """
    transformers = pytest.importorskip("transformers")
    saved = tmp_path / "saved"
    config = transformers.MarianConfig(
        vocab_size=20, d_model=16, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=32, decoder_ffn_dim=32, max_position_embeddings=32,
        pad_token_id=19, eos_token_id=0, decoder_start_token_id=19
    )
    transformers.MarianMTModel(config).save_pretrained(saved)
    cache = tmp_path / "hub"
    repo = cache / "models--org--old"
    places = [("main", "a" * 40, "config.json")] + [
        (f"refs/pr/{number}", str(number) * 40, "model.safetensors")
        for number in numbers
    ]
    for revision, commit, file in places:
        (repo / "refs" / revision).parent.mkdir(parents=True, exist_ok=True)
        (repo / "refs" / revision).write_text(commit)
        (repo / "snapshots" / commit).mkdir(parents=True)
        (repo / "snapshots" / commit / file).write_bytes(
            (saved / file).read_bytes()
        )
    found = (cache, repo, saved)

    return found


def test_huggingface_legacy_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    古い形式の重みで安全な読み方が止まったとき, Hub のボットが変換した
    safetensors で読み直し, それ以外のエラーと見つからないときは読み直さず
    に止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        transformers の読み込み, Hub の問い合わせ, キャッシュの場所を
        差し替えるもの

    Returns
    ----------
    None
    """
    import pickle

    transformers = pytest.importorskip("transformers")
    hub = pytest.importorskip("huggingface_hub")
    constants = pytest.importorskip("huggingface_hub.constants")
    from ml_modelcontrol.external import HuggingFaceModel

    cache, repo, saved = legacy_cache(tmp_path, (3,))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)

    # Hub の名前で読むと古い形式のエラーで止まる (wrapped は transformers 4
    # と同じく OSError に包み, bare は 5 と同じくそのまま出す). 手元の
    # ディレクトリからは読める
    original = transformers.AutoModelForSeq2SeqLM.from_pretrained
    calls: list = []

    def wrapped(name: str, *args: Any, **kwargs: Any) -> Any:
        calls.append((name, kwargs))
        if name == "org/old":
            try:
                raise pickle.UnpicklingError("not in the zipfile format")
            except pickle.UnpicklingError:
                raise OSError("Unable to load weights")
        return original(name, *args, **kwargs)

    def bare(name: str, *args: Any, **kwargs: Any) -> Any:
        calls.append((name, kwargs))
        if name == "org/old":
            raise pickle.UnpicklingError("not in the zipfile format")
        return original(name, *args, **kwargs)

    def network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ネットワークを使った")

    for name in ("HfApi", "get_repo_discussions", "hf_hub_download"):
        monkeypatch.setattr(hub, name, network)

    # 手元だけでは, キャッシュの 1 つだけの変換した重みでネットワークを
    # 使わずに読み直す. 引数はそのまま渡し, 外部のコードは使わない. 読んだ
    # ファイルを残し, モデルの名前は元の名前に戻す
    for loader in (wrapped, bare):
        calls.clear()
        monkeypatch.setattr(
            transformers.AutoModelForSeq2SeqLM, "from_pretrained", loader
        )
        model = HuggingFaceModel(
            "AutoModelForSeq2SeqLM", "org/old", local_files_only=True
        )
        assert model.model.config.d_model == 16
        assert len(calls) == 2 and calls[0][0] == "org/old"
        assert calls[1][1]["trust_remote_code"] is False
        assert calls[1][1]["ignore_mismatched_sizes"] is False
        assert calls[1][1]["local_files_only"] is True
        assert model.weights_file == str(
            (repo / "snapshots" / ("3" * 40) / "model.safetensors").resolve()
        )
        assert model.model.config._name_or_path == "org/old"

    # オフラインの指定でも, 手元だけと同じく Hub を探さない
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    model = HuggingFaceModel("AutoModelForSeq2SeqLM", "org/old")
    assert model.weights_file is not None
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)

    # 読み直さなかったモデルは, 読んだファイルを残さない
    assert HuggingFaceModel(
        "AutoModelForSeq2SeqLM", str(saved)
    ).weights_file is None

    # main 以外のリビジョンでは, キャッシュにあっても探さない
    with pytest.raises(ValueError, match="safetensors の重みを"):
        HuggingFaceModel(
            "AutoModelForSeq2SeqLM", "org/old", revision="v1",
            local_files_only=True
        )

    # 手元に 2 つ以上あると, どれがボットのものか分からないので止める
    second = repo / "snapshots" / ("4" * 40)
    second.mkdir()
    (second / "model.safetensors").write_bytes(
        (saved / "model.safetensors").read_bytes()
    )
    (repo / "refs" / "refs" / "pr" / "4").write_text("4" * 40)
    with pytest.raises(ValueError, match="2 つ以上"):
        HuggingFaceModel(
            "AutoModelForSeq2SeqLM", "org/old", local_files_only=True
        )

    # 手元に無ければ, ネットワークにつないで読むよう添えて止める. 4 は
    # ボットのものでない PR として, ネットワークの段で残す
    (repo / "refs" / "refs" / "pr" / "3").unlink()
    (repo / "refs" / "refs" / "pr" / "4").unlink()
    with pytest.raises(ValueError, match="ネットワークにつないだ状態で一度"):
        HuggingFaceModel(
            "AutoModelForSeq2SeqLM", "org/old", local_files_only=True
        )

    # ネットワークを使ってよいときは, 今の main から作ったボットの PR を
    # Hub で探す (他の利用者の PR と, 古い main から作った PR は使わない)
    class Pull:
        def __init__(self, author: str, number: int) -> None:
            self.is_pull_request = True
            self.status = "open"
            self.author = author
            self.title = "Adding `safetensors` variant of this model"
            self.git_reference = f"refs/pr/{number}"

    class Commit:
        def __init__(self, commit_id: str) -> None:
            self.commit_id = commit_id

    class Api:
        def list_repo_commits(
            self, name: str, revision: str = "main"
        ) -> list:
            parents = {"refs/pr/2": "0" * 40}
            if revision == "main":
                return [Commit("a" * 40)]
            return [Commit("c" * 40), Commit(parents.get(revision, "a" * 40))]

    fetched: list = []

    def download(name: str, file: str, revision: str) -> str:
        fetched.append(revision)
        return str(saved / file)

    monkeypatch.setattr(
        hub, "get_repo_discussions",
        lambda repo_id: [
            Pull("someone", 1), Pull("SFconvertbot", 2),
            Pull("SFconvertbot", 5)
        ]
    )
    monkeypatch.setattr(hub, "HfApi", Api)
    monkeypatch.setattr(hub, "hf_hub_download", download)

    # キャッシュにボットのものでない PR が 1 つだけあっても, ネットワーク
    # を使えるときは Hub で確かめたボットの PR を読む
    (repo / "refs" / "refs" / "pr" / "4").write_text("4" * 40)
    model = HuggingFaceModel("AutoModelForSeq2SeqLM", "org/old")
    assert fetched == ["refs/pr/5"]
    assert model.weights_file == str((saved / "model.safetensors").resolve())

    class Broken:
        def list_repo_commits(self, *args: Any, **kwargs: Any) -> list:
            raise ConnectionError("no route")

    # Hub につながらないときは, キャッシュの 1 つだけの変換した重みを使う
    monkeypatch.setattr(hub, "HfApi", Broken)
    model = HuggingFaceModel("AutoModelForSeq2SeqLM", "org/old")
    assert model.weights_file == str(
        (repo / "snapshots" / ("4" * 40) / "model.safetensors").resolve()
    )

    # キャッシュにも無ければ, 生のエラーでなく案内して止める
    (repo / "refs" / "refs" / "pr" / "4").unlink()
    with pytest.raises(ValueError, match="Hub に問い合わせられません"):
        HuggingFaceModel("AutoModelForSeq2SeqLM", "org/old")

    # 古い形式でないエラーは読み直さない
    def missing(name: str, *args: Any, **kwargs: Any) -> Any:
        raise OSError("no such model")

    monkeypatch.setattr(
        transformers.AutoModelForSeq2SeqLM, "from_pretrained", missing
    )
    with pytest.raises(OSError, match="no such model"):
        HuggingFaceModel("AutoModelForSeq2SeqLM", "org/old")


def test_huggingface_text_seq2seq_registry() -> None:
    """
    文から文への部品が, 元の文の番号とマスクに文の側の入力を足した
    ポートを持ち, 語彙ごとのロジットを出すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    unit = get_unit("hf.AutoModelForSeq2SeqLM")
    assert [(port.name, port.optional) for port in unit.inputs] == [
        ("input_ids", False), ("attention_mask", True),
        ("decoder_input_ids", False), ("decoder_attention_mask", True),
    ]
    assert [port.name for port in unit.outputs] == ["logits"]
    assert "num_labels" not in {param.name for param in unit.params}
    assert unit.offline == {"pretrained": False}
    if not has_module("transformers"):
        assert not unit.available


def test_param_types_of_libraries() -> None:
    """
    数の選択肢 (Literal[8, 16]) と Kornia の数の組の引数が, 正しい値を確認で
    エラーにしないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 数の選択肢は数の種類 (選択肢は choices で確かめる)
    if has_module("segmentation_models_pytorch"):
        params = {
            param.name: param
            for param in get_unit("smp.DeepLabV3Plus").params
        }
        assert params["encoder_output_stride"].types == ["int"]
        spec = one_node_spec(
            "smp.DeepLabV3Plus",
            {"encoder_name": "resnet18", "encoder_output_stride": 16}, "x",
            [1, 3, 32, 32]
        )
        assert [
            issue for issue in validate(spec)
            if issue["code"] == "invalid_value"
        ] == []

    # Kornia の数の組の引数は数 1 つも受け付ける
    if has_module("kornia"):
        params = {
            param.name: param
            for param in get_unit("kornia.RandomBrightness").params
        }
        assert "float" in (params["brightness"].types or [])
