# 公開のモデルを 1 回だけ計算して, 全ての層の特徴を取り出す関数. ネットワークは
# 使わず, 重みが乱数の小さなモデルを保存して読む
import gc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from weakref import ref

import pytest
import torch
from torch import nn

from ml_modelcontrol import get_unit, has_layers, layer_features
from ml_modelcontrol.external import HuggingFaceModel, LayerError
from ml_modelcontrol.layers import averaged, used_positions
from test_public_layers import (
    CONVS, PLACES, SIZES, NoLayers, make_body, save_timm
)

transformers = pytest.importorskip("transformers")


def build(unit: str, folder: Path, **more: Any) -> nn.Module:
    """
    保存したモデルを読む部品を, 評価の状態で作る関数

    Parameters
    ----------
    unit: str
        部品の名前
    folder: Path
        モデルを保存したディレクトリ
    **more: Any
        部品のほかの引数

    Returns
    ----------
    module: nn.Module
        部品
    """
    module = get_unit(unit).builder(
        model_name=str(folder), local_files_only=True, **more
    ).eval()

    return module


def count_runs(module: nn.Module) -> list:
    """
    モデルを計算した回数を数える目印を付ける関数

    Parameters
    ----------
    module: nn.Module
        数えるモデル

    Returns
    ----------
    runs: list
        計算するたびに 1 つ増える並び
    """
    runs: list = []
    module.register_forward_hook(lambda *args: runs.append(1))

    return runs


def mean_of(value: torch.Tensor) -> torch.Tensor:
    """
    位置ごとの特徴を平均する関数

    Parameters
    ----------
    value: torch.Tensor
        (件数, 位置, 特徴) か (件数, 特徴, 高さ, 幅) の値

    Returns
    ----------
    mean: torch.Tensor
        (件数, 特徴) の値
    """
    mean = value.mean(dim=(2, 3)) if value.ndim == 4 else value.mean(dim=1)

    return mean


@pytest.mark.parametrize("name", [*PLACES, "swin-timm", "vit-timm",
                                  "resnet-timm"])
def test_every_number_matches_layer(tmp_path: Path, name: str) -> None:
    """
    どの番号の値も, その番号を layer に書いて計算した値と 1 ビットも違わず, 番号の
    対応を確かめた後は, モデルを 1 回しか計算しないことを確かめる関数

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
    first = 0
    if name.endswith("-timm"):
        save_timm(tmp_path, name.removesuffix("-timm"))
        unit = "hf.AutoVisionModel"
        given = {"pixel_values": torch.rand(2, 3, 32, 64)}
    else:
        unit, whole, _, given = make_body(name)
        whole.save_pretrained(tmp_path)
        first = PLACES[name][1]
    module = build(unit, tmp_path)
    before = {key: value.clone() for key, value in module.state_dict().items()}
    numbers = list(layer_features(module, **given))
    runs = count_runs(module.model)
    found = layer_features(module, **given)
    assert len(runs) == 1
    assert list(found) == numbers == list(range(first, len(numbers) + first))
    with torch.no_grad():
        usual = module(**given).last_hidden_state
        for number, value in found.items():
            one = build(unit, tmp_path, layer=number)(**given)
            assert torch.equal(value, mean_of(one.last_hidden_state)), number
    assert torch.equal(found[numbers[-1]], mean_of(usual))

    # 重みと, 選んである層は変わらない
    assert module.layer is None
    assert all(torch.equal(value, before[key])
               for key, value in module.state_dict().items())


def save_feature_model(folder: Path, kind: str) -> tuple[str, dict, Any]:
    """
    特徴の部品で読む小さなモデルを保存する関数

    Parameters
    ----------
    folder: Path
        保存先のディレクトリ
    kind: str
        種類 (image, audio, padded, text)

    Returns
    ----------
    made: tuple[str, dict, Any]
        部品の名前, 部品の引数, 渡す値
    """
    if kind == "image":
        make_body("dinov2")[1].save_pretrained(folder)
        transformers.BitImageProcessor(
            size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32},
            image_mean=[0.5] * 3, image_std=[0.5] * 3
        ).save_pretrained(folder)
        made = ("hf.ImageFeatures", {"resize": True},
                torch.rand(5, 3, 40, 24))
    elif kind == "audio":
        make_body("hubert")[1].save_pretrained(folder)
        transformers.Wav2Vec2FeatureExtractor(
            sampling_rate=8000, do_normalize=False
        ).save_pretrained(folder)
        made = ("hf.AudioFeatures", {"sampling_rate": 8000},
                torch.rand(5, 2000))
    elif kind == "padded":
        # 特徴抽出器が無音を足して長さをそろえる種類
        make_body("whisper")[1].save_pretrained(folder)
        transformers.WhisperFeatureExtractor(
            feature_size=8, sampling_rate=8000, hop_length=400, n_fft=800,
            chunk_length=1
        ).save_pretrained(folder)
        made = ("hf.AudioFeatures", {"sampling_rate": 8000},
                torch.rand(5, 2000))
    else:
        make_body("bert")[1].save_pretrained(folder)
        mask = torch.arange(6) < torch.tensor([[6], [2], [4], [1], [3]])
        made = ("hf.TextFeatures", {}, torch.stack(
            [torch.randint(1, 20, (5, 6)) * mask, mask.long()], dim=1
        ))

    return made


@pytest.mark.parametrize("kind", ["image", "audio", "padded", "text"])
def test_feature_units_match_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """
    特徴の部品では, どの番号の値も, その番号を layer に書いた部品の summary と 1
    ビットも違わず, 何件かずつに分けて計算しても件の順が変わらないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え
    kind: str
        種類

    Returns
    ----------
    None
    """
    torch.manual_seed(1)
    unit, options, given = save_feature_model(tmp_path, kind)
    module = build(unit, tmp_path, **options)
    if kind != "text":
        # 2 件ずつ
        size = given[0].numel() // (3 if kind == "image" else 1)
        monkeypatch.setattr(type(module), "most", 2 * max(
            size, getattr(module, "limit", None) or 0,
            32 * 32 if kind == "image" else 0
        ))
    found = layer_features(module, given)
    assert list(found) == [0, 1, 2, 3]
    assert len({tuple(row.tolist()) for row in found[1]}) == 5
    with torch.no_grad():
        for number, value in found.items():
            one = build(unit, tmp_path, **options, layer=number)
            assert torch.equal(value, one(given)["summary"]), number
        assert torch.equal(found[3], module(given)["summary"])


def test_mask_leaves_out_padding(tmp_path: Path) -> None:
    """
    文のモデルの部品では, 注意のマスクが 0 の位置を平均に入れないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    make_body("bert")[1].save_pretrained(tmp_path)
    module = build("hf.AutoModel", tmp_path)
    ids = torch.randint(1, 20, (2, 5))
    mask = torch.tensor([[1, 1, 1, 0, 0]] * 2)
    noisy = torch.where(mask == 0, 7, ids)
    found, other = (
        layer_features(module, input_ids=value, attention_mask=mask)
        for value in (ids, noisy)
    )
    whole = layer_features(module, input_ids=ids)
    for number, value in found.items():
        assert torch.allclose(value, other[number], atol=1e-6)
        assert not torch.allclose(value, whole[number], atol=1e-3)


def test_heads_are_left_out(tmp_path: Path) -> None:
    """
    分類の頭が付いた部品では, 頭を除いた本体の層を返し, エンコーダーとデコーダーを
    持つ部品では, エンコーダーの層を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    whole = transformers.HubertForSequenceClassification(
        transformers.HubertConfig(
            **SIZES, **CONVS, num_labels=3, classifier_proj_size=4
        )
    ).eval()
    whole.save_pretrained(tmp_path / "hubert")
    given = {"input_values": torch.rand(2, 400)}
    module = build("hf.AutoModelForAudioClassification", tmp_path / "hubert")
    found = layer_features(module, **given)
    body = layer_features(
        build("hf.AutoAudioModel", tmp_path / "hubert"), **given
    )
    assert list(found) == [0, 1, 2, 3]
    assert all(torch.equal(found[key], body[key]) for key in found)
    runs = count_runs(module.model.base_model)
    layer_features(module, **given)
    assert len(runs) == 1

    # 部品そのものは変わらず, 今までどおり分類の答えを返す
    with torch.no_grad():
        assert torch.equal(module(**given).logits, whole(**given).logits)

    whisper = make_body("whisper")
    transformers.WhisperForConditionalGeneration(
        whisper[1].config
    ).save_pretrained(tmp_path / "whisper")
    module = build("hf.AutoModelForSpeechSeq2Seq", tmp_path / "whisper")
    found = layer_features(
        module, **whisper[3], decoder_input_ids=torch.tensor([[1], [1]])
    )
    body = layer_features(
        build("hf.AutoAudioModel", tmp_path / "whisper"), **whisper[3]
    )
    assert all(torch.equal(found[key], body[key]) for key in body)


def test_other_units_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    公開のモデルを使わない部品と, 途中の層の出力を返さないモデルを, 理由を伝えて断
    ることを確かめる関数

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
    assert not has_layers(nn.Linear(2, 2))
    with pytest.raises(ValueError, match="層を番号で選べません"):
        layer_features(nn.Linear(2, 2), torch.zeros(1, 2))
    monkeypatch.setattr(
        HuggingFaceModel, "read_model",
        lambda self, *args, **options: NoLayers(False)
    )
    module = HuggingFaceModel("AutoModel", str(tmp_path))
    assert has_layers(module)
    with pytest.raises(LayerError, match="途中の層の出力を返さない"):
        layer_features(module, input_ids=torch.zeros(2, 5, dtype=torch.long))


@pytest.mark.parametrize("name", ["hubert", "resnet"])
def test_learning_state_is_kept(tmp_path: Path, name: str) -> None:
    """
    学習の途中で取り出しても, 層を飛ばす設定, 正規化の平均, 学習の状態が変わら
    ず, 評価の状態と同じ値になることを確かめる関数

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
    if name == "hubert":
        whole.config.layerdrop = 0.9
    whole.save_pretrained(tmp_path)
    module = build(unit, tmp_path)
    wanted = layer_features(module, **given)
    module.train()
    first = next(module.model.children()).eval()
    before = {key: value.clone() for key, value in
              module.state_dict().items()}
    found = layer_features(module, **given)
    assert all(torch.equal(found[key], wanted[key]) for key in wanted)
    assert module.training and not first.training
    assert all(torch.equal(value, before[key])
               for key, value in module.state_dict().items())
    if name == "hubert":
        assert module.model.config.layerdrop == 0.9


def test_learning_state_is_kept_in_threads(tmp_path: Path) -> None:
    """
    学習の状態の部品を複数のスレッドから同時に呼んでも, 評価の状態と同じ値にな
    り, 終わった後に学習の状態へ戻ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    unit, whole, _, given = make_body("hubert")
    whole.config.layerdrop = 0.9
    whole.save_pretrained(tmp_path)
    module = build(unit, tmp_path)
    wanted = layer_features(module, **given)
    module.train()
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(
            lambda number: layer_features(module, **given), range(40)
        ))
    assert all(torch.equal(found[key], wanted[key])
               for found in results for key in wanted)
    assert all(part.training for part in module.modules())


def test_other_threads_are_not_mixed(tmp_path: Path) -> None:
    """
    番号と層の対応を確かめている間に, 別のスレッドが同じモデルを計算しても, 対応
    を決められることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    whole = make_body("bert")[1]
    transformers.BertForSequenceClassification(
        whole.config
    ).save_pretrained(tmp_path)
    module = build("hf.AutoModelForSequenceClassification", tmp_path)
    ids = torch.randint(1, 20, (2, 5))
    other = build("hf.AutoModelForSequenceClassification", tmp_path)
    wanted = layer_features(other, input_ids=ids)
    runs: list = []

    def run_elsewhere(*args: Any) -> None:
        # 始めの計算の途中で, 別のスレッドで同じモデルを計算し終える
        if not runs:
            runs.append(1)
            with ThreadPoolExecutor(1) as pool:
                pool.submit(module, input_ids=ids).result()

    layers = module.model.base_model.encoder.layer
    layers[1].register_forward_pre_hook(run_elsewhere)
    found = layer_features(module, input_ids=ids)
    assert runs and list(found) == list(wanted)
    assert all(torch.equal(found[key], wanted[key]) for key in wanted)


def test_replaced_body_is_located_again(tmp_path: Path) -> None:
    """
    本体を層の数が違うものに入れ替えた後は, 番号と層の対応を確かめ直すことを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    config = make_body("bert")[1].config
    transformers.BertForSequenceClassification(config).save_pretrained(
        tmp_path
    )
    module = build("hf.AutoModelForSequenceClassification", tmp_path)
    ids = torch.randint(1, 20, (2, 5))
    assert list(layer_features(module, input_ids=ids)) == [0, 1, 2, 3]
    shorter = type(config)(**{**config.to_dict(), "num_hidden_layers": 2})
    module.model.bert = transformers.BertModel(shorter).eval()
    assert list(layer_features(module, input_ids=ids)) == [0, 1, 2]


def test_channels_are_found_in_any_unit(tmp_path: Path) -> None:
    """
    特徴を最後の次元に並べる画像のモデルでは, 画像の部品でなくても, 全ての層を画
    像の部品と同じ軸で平均することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_timm(tmp_path)
    given = {"pixel_values": torch.rand(3, 3, 32, 64)}
    wanted = layer_features(build("hf.AutoVisionModel", tmp_path), **given)
    found = layer_features(build("hf.AutoModel", tmp_path), **given)
    assert list(found) == list(wanted)
    assert all(torch.equal(found[key], wanted[key]) for key in wanted)

    # 分類の頭を分けられないモデルは, 使える部品を案内する
    module = build("hf.AutoModelForImageClassification", tmp_path,
                   pretrained=False, num_labels=2)
    with pytest.raises(LayerError, match="hf.AutoVisionModel"):
        layer_features(module, **given)


def test_sound_mask_is_moved_to_steps(tmp_path: Path) -> None:
    """
    波形の注意のマスクを刻みごとのマスクに直して, 余白の刻みを平均に入れないこと
    と, 直せないモデルでは断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    make_body("hubert")[1].save_pretrained(tmp_path)
    module = build("hf.AutoAudioModel", tmp_path)
    given = {"input_values": torch.rand(2, 400), "attention_mask": (
        torch.arange(400) < torch.tensor([[400], [200]])
    ).long()}
    found = layer_features(module, **given)
    with torch.no_grad():
        hidden = module(**given).last_hidden_state
    steps = int(module.model._get_feat_extract_output_lengths(
        torch.tensor(200)
    ))
    assert 0 < steps < hidden.shape[1]
    wanted = torch.stack([hidden[0].mean(dim=0),
                          hidden[1, :steps].mean(dim=0)])
    assert torch.allclose(found[3], wanted, atol=1e-6)

    # 短すぎて, 刻みが 1 つも無い件
    short = {**given, "attention_mask": (
        torch.arange(400) < torch.tensor([[400], [12]])
    ).long()}
    with pytest.raises(ValueError, match="2 件目が短すぎて"):
        layer_features(module, **short)

    # 長さを 1 件ずつしか直せないモデル
    body = SimpleNamespace(model=SimpleNamespace(
        _get_feat_extract_output_lengths=lambda length: int(length) // 10
    ))
    used = used_positions(body, given["attention_mask"], torch.zeros(2, 40, 3))
    assert used.sum(dim=1).tolist() == [40, 20]

    # 長さを直す関数が無いモデルと, 途中の層だけ刻みの数が違うモデル
    body = SimpleNamespace(model=nn.Identity())
    with pytest.raises(LayerError, match="余白を除けません"):
        used_positions(body, given["attention_mask"], hidden)
    transformers.SEWModel(transformers.SEWConfig(
        **SIZES, **CONVS, squeeze_factor=2
    )).save_pretrained(tmp_path / "sew")
    module = build("hf.AutoAudioModel", tmp_path / "sew")
    with pytest.raises(LayerError, match="余白を除けません"):
        layer_features(module, **given)

    # 余白が無ければ, マスクを付けても付けなくても同じ
    waves = given["input_values"]
    whole = layer_features(module, input_values=waves)
    masked = layer_features(module, input_values=waves,
                            attention_mask=torch.ones(2, 400))
    assert all(torch.equal(masked[key], whole[key]) for key in whole)


def test_wrong_inputs_stop_like_forward(tmp_path: Path) -> None:
    """
    部品の受け取らない名前と, 部品に合わない入力を, 部品を計算するときと同じく断
    り, 位置で渡した値は同じ順で受け取ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    make_body("bert")[1].save_pretrained(tmp_path / "bert")
    make_body("hubert")[1].save_pretrained(tmp_path / "hubert")
    module = build("hf.AutoModel", tmp_path / "bert")
    ids = torch.randint(1, 20, (2, 5))
    mask = torch.tensor([[1, 1, 1, 0, 0]] * 2)
    with pytest.raises(TypeError, match="attention_masks"):
        layer_features(module, input_ids=ids, attention_masks=mask)
    named = layer_features(module, input_ids=ids, attention_mask=mask)
    placed = layer_features(module, ids, mask)
    assert all(torch.equal(placed[key], named[key]) for key in named)
    sound = build("hf.AutoModel", tmp_path / "hubert")
    with pytest.raises(ValueError, match="音声の部品を使ってください"):
        layer_features(sound, input_values=torch.rand(2, 400))

    # 特徴の部品も, 計算するときと同じ文で断る
    for kind, wrong in (("image", torch.rand(2, 3, 32, 32) * 255),
                        ("text", torch.ones(2, 5, dtype=torch.long))):
        unit, options, _ = save_feature_model(tmp_path / kind, kind)
        module = build(unit, tmp_path / kind, **options)
        with pytest.raises(ValueError) as usual:
            module(wrong)
        with pytest.raises(ValueError) as raised:
            layer_features(module, wrong)
        assert str(raised.value) == str(usual.value)


def test_text_encoders_are_used(tmp_path: Path) -> None:
    """
    エンコーダーとデコーダーを持つ文のモデルは, 頭が無くてもエンコーダーの層を返
    し, 前の計算の控えと部品を持ち続けないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    transformers.T5ForConditionalGeneration(transformers.T5Config(
        vocab_size=20, d_model=8, d_kv=4, d_ff=8, num_layers=2, num_heads=2,
        decoder_start_token_id=0
    )).save_pretrained(tmp_path)
    ids = torch.randint(1, 20, (2, 5))
    starts = torch.zeros(2, 1, dtype=torch.long)
    wanted = layer_features(HuggingFaceModel(
        "AutoTextModel", str(tmp_path), local_files_only=True
    ), ids)
    for unit in ("hf.AutoModel", "hf.AutoModelForSeq2SeqLM"):
        module = build(unit, tmp_path)
        with torch.no_grad():
            module(input_ids=ids, decoder_input_ids=starts)
        found = layer_features(module, input_ids=ids,
                               decoder_input_ids=starts)
        assert list(found) == list(wanted) == [0, 1, 2]
        assert all(torch.equal(found[key], wanted[key]) for key in wanted)
        kept = module.encoded
        module.encoded = None
        if kept is not None:
            kept = ref(kept[2].last_hidden_state)
            gc.collect()
            assert kept() is None

        # 自分を指す目印が付いた部品も, 使い終われば消える
        module.register_forward_hook(lambda *given, own=module: None)
        mark = ref(module)
        del module
        gc.collect()
        assert mark() is None


def test_last_layer_keeps_image_feature(tmp_path: Path) -> None:
    """
    全ての層を取り出したときも, 最後の層には, モデルが作った画像全体の特徴
    (pooler_output) が残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    torch.manual_seed(0)
    transformers.ViTModel(transformers.ViTConfig(
        image_size=32, patch_size=8, **SIZES
    )).save_pretrained(tmp_path)
    module = build("hf.AutoVisionModel", tmp_path)
    given = {"pixel_values": torch.rand(2, 3, 32, 32)}
    with torch.no_grad():
        usual = module(**given)
        found = module.every_layer(**given)
    assert torch.equal(found[3].pooler_output, usual.pooler_output)
    assert not torch.equal(usual.pooler_output,
                           usual.last_hidden_state[:, 0])
    assert found[1].pooler_output is None


def test_half_values_do_not_overflow() -> None:
    """
    半分の精度の長い件でも, 平均の途中で上限を超えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    hidden = torch.full((1, 1000, 2), 200.0, dtype=torch.float16)
    found = averaged(hidden, torch.ones(1, 1000))
    assert torch.equal(found, torch.full((1, 2), 200.0))
