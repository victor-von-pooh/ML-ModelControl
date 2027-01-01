# 公開のモデルの選んだ層の特徴に頭を付けた同梱の例 (pretrained_layer_...). ネッ
# トワークは使わず, 重みが乱数の小さなモデルを保存して読む
from pathlib import Path
from typing import Any, Optional

import pytest
import torch

from ml_modelcontrol import (
    build_model, get_unit, infer, list_examples, load_example,
    pretrained_info
)

# 例の種類ごとの, 特徴を取り出す部品, 部品に書いておく引数, 層の数, 出力の形が違
# う 2 つのモデル
KINDS = {
    "audio": ("hf.AudioFeatures",
              {"model_name": "openai/whisper-tiny", "sampling_rate": 16000},
              4, ["hubert", "whisper"]),
    "image": ("hf.ImageFeatures",
              {"model_name": "facebook/dinov2-small", "resize": True},
              12, ["dinov2", "resnet"]),
    "text": ("hf.TextFeatures",
             {"model_name": "sentence-transformers/"
                            "paraphrase-multilingual-MiniLM-L12-v2"},
             12, ["bert", "t5"])
}

# 役割ごとの, 出力の名前と, 例に書いておく出力の幅
ROLES = {
    "classifier": ("logits", {"audio": 10, "image": 10, "text": 2}),
    "regressor": ("value", {"audio": 1, "image": 1, "text": 1})
}

# 例の種類, 役割, モデルの組
CASES = [(kind, role, shape) for kind, (*_, shapes) in KINDS.items()
         for role in ROLES for shape in shapes]

# 小さな Transformer の大きさ (層は 2 つ), 音の周波数, 画像の 1 辺, 番号の種類の数
SIZES = {"hidden_size": 8, "num_hidden_layers": 2, "num_attention_heads": 2,
         "intermediate_size": 16}
RATE, SIDE, WORDS = 16000, 28, 20

# 画像のモデルが学習したときの平均と標準偏差
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def save_body(folder: Path, shape: str) -> Any:
    """
    小さなモデルと, 前処理の設定を保存する関数

    学習の間に値をでたらめに落とす割合と重みは, 影響と層ごとの違いが分かるよう
    に大きくしておく

    Parameters
    ----------
    folder: Path
        保存先のディレクトリ
    shape: str
        モデルの種類 (KINDS の最後の要素のどれか)

    Returns
    ----------
    body: Any
        保存したモデルのうち, 特徴を出す側 (評価の状態)
    """
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    if shape == "hubert":
        body = transformers.HubertModel(transformers.HubertConfig(
            **SIZES, conv_dim=(8, 8), conv_stride=(5, 4), conv_kernel=(10, 8),
            num_feat_extract_layers=2, num_conv_pos_embeddings=4,
            num_conv_pos_embedding_groups=2, hidden_dropout=0.5,
            initializer_range=0.5
        ))
        setting = transformers.Wav2Vec2FeatureExtractor(
            sampling_rate=RATE, do_normalize=True
        )
    elif shape == "whisper":
        body = transformers.WhisperModel(transformers.WhisperConfig(
            vocab_size=16, d_model=8, encoder_layers=2, decoder_layers=1,
            encoder_attention_heads=2, decoder_attention_heads=2,
            encoder_ffn_dim=16, decoder_ffn_dim=16, num_mel_bins=8,
            max_source_positions=100, pad_token_id=0, bos_token_id=1,
            eos_token_id=2, decoder_start_token_id=1, dropout=0.5,
            init_std=0.5
        ))
        setting = transformers.WhisperFeatureExtractor(
            feature_size=8, sampling_rate=RATE, hop_length=160,
            chunk_length=2, n_fft=400
        )
    elif shape in ("dinov2", "resnet"):
        body = transformers.Dinov2Model(transformers.Dinov2Config(
            image_size=SIDE, patch_size=14, hidden_size=8, mlp_ratio=2,
            num_hidden_layers=2, num_attention_heads=2,
            hidden_dropout_prob=0.5, initializer_range=0.5
        )) if shape == "dinov2" else transformers.ResNetModel(
            transformers.ResNetConfig(
                embedding_size=8, hidden_sizes=[12, 24], depths=[1, 1],
                layer_type="basic"
            )
        )
        setting = transformers.BitImageProcessor(
            size={"shortest_edge": SIDE},
            crop_size={"height": SIDE, "width": SIDE},
            image_mean=MEAN, image_std=STD
        )
    else:
        body = transformers.BertModel(transformers.BertConfig(
            vocab_size=WORDS, max_position_embeddings=16,
            hidden_dropout_prob=0.5, initializer_range=0.5, **SIZES
        )) if shape == "bert" else transformers.T5Model(transformers.T5Config(
            vocab_size=WORDS, d_model=8, d_kv=4, d_ff=16, num_layers=2,
            num_heads=2, decoder_start_token_id=0, dropout_rate=0.5
        ))
        setting = None
    body.save_pretrained(folder)
    if setting is not None:
        setting.save_pretrained(folder)
    if shape in ("whisper", "t5"):
        body = body.get_encoder()

    return body.eval()


def dataset_batch(kind: str, sides: tuple[int, int]) -> torch.Tensor:
    """
    ML-EDA が書き出す配列と同じ形の, 4 件の値を作る関数

    Parameters
    ----------
    kind: str
        例の種類
    sides: tuple[int, int]
        画像の高さと幅

    Returns
    ----------
    batch: torch.Tensor
        音声は (件数, チャンネル, 標本の数), 画像は 0 から 1 の (件数, チャンネル,
        高さ, 幅), 文は番号とマスクの 2 行を持つ (件数, 2, 長さ) の int64
    """
    generator = torch.Generator().manual_seed(0)
    if kind == "audio":
        return torch.rand(4, 1, RATE, generator=generator) - 0.5
    if kind == "image":
        return torch.rand(4, 3, *sides, generator=generator)
    batch = torch.zeros(4, 2, 6, dtype=torch.int64)
    for row, count in zip(batch, (6, 4, 3, 2)):
        row[0, :count] = torch.randint(1, WORDS, (count,),
                                       generator=generator)
        row[1, :count] = 1

    return batch


def model_values(kind: str, batch: torch.Tensor) -> list[torch.Tensor]:
    """
    学習のスクリプト (ML-Quest のテンプレート) と同じ分け方で, 1 件の配列をモデルの入力の
    並びにする関数

    Parameters
    ----------
    kind: str
        例の種類
    batch: torch.Tensor
        データセットの配列

    Returns
    ----------
    values: list[torch.Tensor]
        定義の順に渡す入力 (文は 0 行目の番号と 1 行目のマスクの 2 つ)
    """
    values = [batch[:, 0], batch[:, 1]] if kind == "text" else [batch]

    return values


def official_summary(
    folder: Path, body: Any, shape: str, batch: torch.Tensor, layer: int
) -> torch.Tensor:
    """
    1 件に 1 つの特徴を, このライブラリを使わずに transformers だけで求める関数

    Parameters
    ----------
    folder: Path
        モデルを保存したディレクトリ
    body: Any
        特徴を出す側のモデル
    shape: str
        モデルの種類
    batch: torch.Tensor
        データセットの配列
    layer: int
        層の番号 (2 は最後の層)

    Returns
    ----------
    summary: torch.Tensor
        特徴 (件数, 特徴)
    """
    transformers = pytest.importorskip("transformers")
    more = {}
    if shape in ("hubert", "whisper"):
        extractor = transformers.AutoFeatureExtractor.from_pretrained(folder)
        rows = [row.numpy() for row in batch[:, 0]]
        given = extractor(rows, sampling_rate=RATE, return_tensors="pt")[
            body.main_input_name
        ]
    elif shape in ("dinov2", "resnet"):
        mean, std = (torch.tensor(side)[:, None, None] for side in (MEAN, STD))
        given = (batch - mean) / std
    else:
        given, more = batch[:, 0], {"attention_mask": batch[:, 1]}
    with torch.no_grad():
        found = body(given, output_hidden_states=True, **more)
    hidden = found.last_hidden_state if layer == 2 else (
        found.hidden_states[layer]
    )

    # 種類ごとのまとめ方. Whisper は 2 秒にそろえるので, 1 秒の音は前の半分
    if shape == "resnet":
        summary = hidden.mean(dim=(2, 3))
    elif shape == "dinov2":
        summary = hidden[:, 0]
    elif shape in ("bert", "t5"):
        used = batch[:, 1, :, None]
        summary = (hidden * used).sum(dim=1) / used.sum(dim=1)
    else:
        count = hidden.shape[1] // (2 if shape == "whisper" else 1)
        summary = hidden[:, :count].mean(dim=1)

    return summary


def fitted_example(
    name: str, folder: Path, batch: torch.Tensor, width: int,
    layer: Optional[int] = None
) -> dict:
    """
    例のモデルの名前, 入力の形, 層の番号, 頭の幅だけを書き換えた定義を作る関数

    Parameters
    ----------
    name: str
        例の名前
    folder: Path
        モデルを保存したディレクトリ
    batch: torch.Tensor
        データセットの配列
    width: int
        選んだ層の特徴の幅
    layer: Optional[int] = None
        層の番号 (None なら書かない)

    Returns
    ----------
    spec: dict
        定義
    """
    spec = load_example(name)
    nodes = spec["nodes"]
    nodes["backbone"]["params"].update(
        model_name=str(folder), local_files_only=True,
        **({} if layer is None else {"layer": layer})
    )
    values = model_values(name.split("_")[2], batch)
    for port, value in zip(spec["inputs"].values(), values, strict=True):
        port["shape"] = list(value.shape)
    nodes["norm"]["params"]["num_features"] = width
    nodes["head"]["params"]["in_features"] = width

    return spec


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("kind", KINDS)
def test_layer_example_matches_dataset(kind: str, role: str) -> None:
    """
    例の入力の名前, 軸, 型が ML-EDA の書き出す配列に合い, 学習済みの重みを読むノードの
    外に頭があり, 層を測るときと同じ設定で特徴を取り出すことを確かめる関数

    Parameters
    ----------
    kind: str
        例の種類
    role: str
        例の役割

    Returns
    ----------
    None
    """
    name = f"pretrained_layer_{kind}_{role}"
    unit, params, last, _ = KINDS[kind]
    output, widths = ROLES[role]
    spec = load_example(name)
    assert spec["name"] == name

    # 入力. 表と文でないデータの名前は x, 番号にした文は 2 つに分かれて届く
    given = {
        "audio": {"x": ([2, 1, 80000], "float32")},
        "image": {"x": ([2, 3, 224, 224], "float32")},
        "text": {"input_ids": ([2, 128], "int64"),
                 "attention_mask": ([2, 128], "int64")}
    }[kind]
    assert {
        key: (port["shape"], port.get("dtype", "float32"))
        for key, port in spec["inputs"].items()
    } == given
    assert list(spec["inputs"]) == list(given)
    # (0 だけのマスクだと, 形を調べるときに読む語が無い)
    assert [port.get("fill") for port in spec["inputs"].values()] == (
        [None, "ones"] if kind == "text" else [None]
    )

    # 重みを読むのは backbone だけ (ネットワークを使わずに判定). 層は書かない
    nodes = spec["nodes"]
    assert [
        key for key, node in nodes.items()
        if pretrained_info(node["unit"], node.get("params"), fetch=False)
    ] == ["backbone"]
    assert nodes["backbone"]["unit"] == unit
    assert nodes["backbone"]["params"] == params
    assert "layer" in {param.name for param in get_unit(unit).params}
    assert nodes["backbone"]["eval_mode"] is True

    # 1 件に 1 つの特徴を, バッチ正規化でそろえて頭へ
    assert nodes["norm"]["unit"] == "nn.BatchNorm1d"
    assert nodes["norm"]["params"] == {"num_features": 384}
    assert nodes["norm"]["inputs"] == "backbone:summary"
    assert nodes["head"]["inputs"] == "norm"
    assert nodes["head"]["params"] == {
        "in_features": 384, "out_features": widths[kind]
    }
    assert spec["outputs"] == {output: "head"}

    # 一覧に出る説明に, 既定のモデルと選べる番号
    listed = {item["name"]: item["description"] for item in list_examples()}
    assert params["model_name"] in listed[name]
    assert f"既定のモデルでは 0 から {last})" in listed[name]
    assert ("どの画像でも同じ値" in listed[name]) == (kind == "image")


@pytest.mark.parametrize("kind, role, shape", CASES)
def test_layer_example_learns_only_head(
    tmp_path: Path, kind: str, role: str, shape: str
) -> None:
    """
    形の推定, 組み立て, 1 回の計算, 微分が通り, 学習済みの重みを読むノードを止めると,
    頭とその前の正規化だけが変わることを確かめる関数

    画像は, モデルが学習した大きさと違うものを渡す

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    kind: str
        例の種類
    role: str
        例の役割
    shape: str
        モデルの種類

    Returns
    ----------
    None
    """
    save_body(tmp_path, shape)
    name = f"pretrained_layer_{kind}_{role}"
    batch = dataset_batch(kind, (20, 24))
    values = model_values(kind, batch)
    width = 24 if shape == "resnet" else 8

    # 幅の違うモデルに替えただけなら, 直す値の文で止まる
    result = infer(fitted_example(name, tmp_path, batch, 384))
    assert not result["ok"]
    assert f"num_features を {width} に" in result["nodes"]["norm"]["error"]
    spec = fitted_example(name, tmp_path, batch, width)
    result = infer(spec)
    assert result["ok"], result
    output, widths = ROLES[role]
    assert result["outputs"][output]["shape"] == [4, widths[kind]]

    # 頭だけ学習する作り方と同じ止め方で 1 回の更新 (統計も比べる)
    model = build_model(spec, seed=0).train()
    model.nodes["backbone"].requires_grad_(False)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    optimizer = torch.optim.SGD(
        [value for value in model.parameters() if value.requires_grad], lr=0.1
    )
    found = model(*values)
    assert found.shape == (4, widths[kind])
    found.square().mean().backward()
    optimizer.step()
    changed = {
        key.split(".")[1] for key, value in model.state_dict().items()
        if not torch.equal(value, before[key])
    }
    assert changed == {"norm", "head"}

    # 全体を微調整する作り方では, 学習済みのモデルの重みまで微分が届く
    model.requires_grad_(True)
    model(*values).square().mean().backward()
    slopes = [value.grad for value in model.nodes["backbone"].parameters()]
    assert any(slope is not None and bool(slope.any()) for slope in slopes)


@pytest.mark.parametrize("kind, role, shape", CASES)
def test_layer_example_uses_picked_layer(
    tmp_path: Path, kind: str, role: str, shape: str
) -> None:
    """
    layer を書くとその層の, 省くと最後の層の特徴が, 学習の間も評価の状態の値のまま
    正規化に渡ることを, transformers だけで求めた値と比べて確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    kind: str
        例の種類
    role: str
        例の役割
    shape: str
        モデルの種類

    Returns
    ----------
    None
    """
    body = save_body(tmp_path, shape)
    batch = dataset_batch(kind, (SIDE, SIDE))
    wanted = [official_summary(tmp_path, body, shape, batch, layer)
              for layer in range(3)]

    # 正規化に渡った値を控える. 段を重ねるモデルは, 層ごとに幅が違う
    for layer in (None, 0, 1, 2):
        expected = wanted[2 if layer is None else layer]
        spec = fitted_example(f"pretrained_layer_{kind}_{role}", tmp_path,
                              batch, expected.shape[1], layer)
        model = build_model(spec, seed=0).train()
        seen: list[torch.Tensor] = []
        model.nodes["norm"].register_forward_pre_hook(
            lambda _, args, named: seen.extend([*args, *named.values()]),
            with_kwargs=True
        )
        model(*model_values(kind, batch))
        assert torch.allclose(seen[0], expected, atol=1e-4), layer

    # 層を取り違えたら気づける値かの確認 (段を重ねるモデルは幅で分かる)
    if shape != "resnet":
        assert not torch.allclose(wanted[0], wanted[1], atol=1e-2)
        assert not torch.allclose(wanted[1], wanted[2], atol=1e-2)
