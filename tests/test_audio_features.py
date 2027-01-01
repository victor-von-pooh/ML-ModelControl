# 公開の音のモデルから特徴を取り出す部品 (hf.AudioFeatures). ネットワークは使
# わず, 重みが乱数の小さなモデルを保存して読む
from pathlib import Path
from typing import Any

import pytest
import torch

from ml_modelcontrol import build_model, export_python, get_unit, infer
from ml_modelcontrol.external import AudioFeatures

transformers = pytest.importorskip("transformers")

# 小さな Transformer の大きさと, 1 秒の標本の数
SIZES = {"hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2,
         "intermediate_size": 16}
RATE = 8000


def save_ears(folder: Path, kind: str = "hubert", **changes: Any) -> Any:
    """
    小さな音のモデルと, 特徴抽出器の設定を保存する関数

    Parameters
    ----------
    folder: Path
        保存先のディレクトリ
    kind: str = "hubert"
        モデルの種類 (hubert は波形, bert はメルスペクトログラムを受け取る.
        whisper は 2 秒に足りない分を無音で埋め, ast は決まった長さに切る)
    **changes: Any
        モデルの設定に足す値

    Returns
    ----------
    model: Any
        保存したモデル (評価の状態)
    """
    torch.manual_seed(0)
    if kind == "hubert":
        model = transformers.HubertModel(transformers.HubertConfig(**{
            **SIZES, "conv_dim": (8, 8), "conv_stride": (5, 4),
            "conv_kernel": (10, 8), "num_feat_extract_layers": 2,
            "num_conv_pos_embeddings": 4, "num_conv_pos_embedding_groups": 2,
            "hidden_dropout": 0.0, "attention_dropout": 0.0, "layerdrop": 0.0,
            "activation_dropout": 0.0, "feat_proj_dropout": 0.0, **changes
        }))
        extractor = transformers.Wav2Vec2FeatureExtractor(
            sampling_rate=RATE, do_normalize=True
        )
    elif kind == "bert":
        model = transformers.Wav2Vec2BertModel(
            transformers.Wav2Vec2BertConfig(
                **SIZES, feature_projection_input_dim=160
            )
        )
        extractor = transformers.SeamlessM4TFeatureExtractor(
            sampling_rate=RATE
        )
    elif kind == "whisper":
        model = transformers.WhisperModel(transformers.WhisperConfig(
            vocab_size=16, d_model=8, encoder_layers=1, decoder_layers=1,
            encoder_attention_heads=2, decoder_attention_heads=2,
            encoder_ffn_dim=16, decoder_ffn_dim=16, num_mel_bins=8,
            max_source_positions=50, pad_token_id=0, bos_token_id=1,
            eos_token_id=2, decoder_start_token_id=1
        ))
        extractor = transformers.WhisperFeatureExtractor(
            feature_size=8, sampling_rate=RATE, hop_length=160,
            chunk_length=2, n_fft=400
        )
    else:
        model = transformers.ASTModel(transformers.ASTConfig(
            **SIZES, max_length=64, num_mel_bins=16
        ))
        extractor = transformers.ASTFeatureExtractor(
            sampling_rate=RATE, num_mel_bins=16, max_length=64
        )
    model.save_pretrained(folder)
    extractor.save_pretrained(folder)

    return model.eval()


def ears_spec(folder: Path, length: int = RATE, rate: int = RATE) -> dict:
    """
    保存したモデルの特徴と, 音全体の特徴を返す定義を作る関数

    Parameters
    ----------
    folder: Path
        モデルを保存したディレクトリ
    length: int = RATE
        標本の数
    rate: int = RATE
        渡す音のサンプリング周波数

    Returns
    ----------
    spec: dict
        定義
    """
    spec = {
        "format_version": 1, "name": "ears",
        "inputs": {"audio": {"shape": [2, length]}},
        "nodes": {"ears": {
            "unit": "hf.AudioFeatures", "params": {
                "model_name": str(folder), "sampling_rate": rate,
                "local_files_only": True
            },
            "inputs": {"audio": "audio"}
        }},
        "outputs": {"features": "ears:features", "summary": "ears:summary"}
    }

    return spec


def sound(length: int = RATE) -> torch.Tensor:
    """
    高さと大きさの違う 2 つの音を作る関数

    Parameters
    ----------
    length: int = RATE
        標本の数

    Returns
    ----------
    audio: torch.Tensor
        波形 (2, 標本の数)
    """
    times = torch.arange(length) / RATE
    audio = torch.stack([
        0.5 * torch.sin(2 * torch.pi * 220 * times),
        0.1 * torch.sin(2 * torch.pi * 660 * times)
    ])

    return audio


@pytest.mark.parametrize("kind", ["hubert", "bert", "whisper"])
def test_same_as_official(tmp_path: Path, kind: str) -> None:
    """
    波形を渡すと, 配布元の特徴抽出器を通したときと同じ特徴になることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    kind: str
        モデルの種類

    Returns
    ----------
    None
    """
    source, audio = save_ears(tmp_path, kind), sound()
    source = source.get_encoder() if kind == "whisper" else source
    values = transformers.AutoFeatureExtractor.from_pretrained(tmp_path)(
        [wave.numpy() for wave in audio], sampling_rate=RATE,
        return_tensors="pt"
    )[source.main_input_name]
    with torch.no_grad():
        wanted = source(values).last_hidden_state
        found = build_model(ears_spec(tmp_path)).eval()(audio=audio)

    # 2 秒に足りない分を無音で埋めるモデルは, 渡した 1 秒の刻みだけを返す
    if kind == "whisper":
        assert wanted.shape == (2, 50, 8)
        wanted = wanted[:, :25]
    assert torch.allclose(found["features"], wanted, atol=1e-5)
    assert torch.allclose(found["summary"], wanted.mean(1), atol=1e-5)
    assert not torch.allclose(wanted[0], wanted[1], atol=1e-3)

    # 形の推定と, 書き出したコードでも同じ
    spec = ears_spec(tmp_path)
    result = infer(spec)
    assert result["ok"], result
    assert result["outputs"]["features"]["shape"] == list(wanted.shape)
    assert result["outputs"]["summary"]["shape"] == [2, 8]
    scope: dict = {}
    exec(export_python(spec), scope)
    with torch.no_grad():
        again = scope["Model"]().eval()(audio[:, None])
    assert torch.equal(again["features"], found["features"])


@pytest.mark.parametrize(("change", "message"), [
    (lambda x: x * 32767, "渡した値は -1.638e"),
    (lambda x: (x * 32767).to(torch.int16), "-1 から 1 の小数"),
    (lambda x: (x - x.mean()) / x.std() * 2, "学習済みのモデルの特徴の抽出"),
    (lambda x: x * float("nan"), "渡した値は nan"),
    (lambda x: torch.stack([x, x], dim=1), "チャンネル数の統一"),
    (lambda x: x[0], "渡した値は 8000"),
    (lambda x: x[:, :0], "渡した値は 2 x 0"),
    (lambda x: x[:, :20], "20 個の標本"),
    (lambda x: x.requires_grad_(), "勾配が途切れます")
])
def test_wrong_sounds_stop(
    tmp_path: Path, change: Any, message: str
) -> None:
    """
    値の範囲, チャンネルの数, 長さが合わない音では, 違う特徴を返さずに止まるこ
    とを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    change: Any
        正しい波形から, 間違えた波形を作る関数
    message: str
        エラーに入る文

    Returns
    ----------
    None
    """
    save_ears(tmp_path)
    model = build_model(ears_spec(tmp_path)).eval()

    # 周波数を変えた後に 1 を少し超えた音は受け取る
    assert model(audio=2.2 * sound())["features"].ndim == 3
    with pytest.raises(ValueError, match=message):
        model(audio=change(sound()))


def test_wrong_rate_stops_before_weights(tmp_path: Path) -> None:
    """
    モデルが学習した周波数と違う音では, 重みを読む前に止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_ears(tmp_path)
    for path in tmp_path.glob("*.safetensors"):
        path.unlink()
    with pytest.raises(ValueError, match="8,000 Hz にそろえてください"):
        build_model(ears_spec(tmp_path, rate=16000))


def test_long_sound_stops(tmp_path: Path) -> None:
    """
    一度に読める長さを超えた音を, 黙って切らずに止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_ears(tmp_path, "whisper")
    model = build_model(ears_spec(tmp_path)).eval()
    assert model(audio=sound(2 * RATE))["features"].shape == (2, 50, 8)
    assert model(audio=sound(RATE + 1))["features"].shape == (2, 26, 8)
    with pytest.raises(ValueError, match="2 秒までです .渡した音は 2.5 秒"):
        model(audio=sound(5 * RATE // 2))


def test_unusable_models_stop(tmp_path: Path) -> None:
    """
    長さを切るモデル, 音のモデルでないもの, 特徴抽出の設定や重みが足りないモデ
    ルを断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_ears(tmp_path / "ast", "ast")
    with pytest.raises(ValueError, match="決まった長さに切る"):
        build_model(ears_spec(tmp_path / "ast"))

    save_ears(tmp_path / "bare")
    (tmp_path / "bare" / "preprocessor_config.json").unlink()
    with pytest.raises(ValueError, match="音の特徴抽出の設定"):
        build_model(ears_spec(tmp_path / "bare"))

    # 文のモデルに, 音の特徴抽出の設定だけが付いている
    save_ears(tmp_path / "text")
    transformers.BertModel(transformers.BertConfig(
        vocab_size=16, **SIZES
    )).save_pretrained(tmp_path / "text")
    with pytest.raises(ValueError, match="波形やメルスペクトログラム"):
        build_model(ears_spec(tmp_path / "text"))

    # 配布元の重みに, 2 つ目の層が無い
    save_ears(tmp_path / "part")
    config = transformers.HubertConfig.from_pretrained(tmp_path / "part")
    config.num_hidden_layers = 2
    config.save_pretrained(tmp_path / "part")
    with pytest.raises(ValueError, match="個の層の値がありません"):
        build_model(ears_spec(tmp_path / "part"))


def test_learning_is_steady(tmp_path: Path) -> None:
    """
    学習の状態でも, 音の一部をでたらめに隠さず, 重みに勾配が届くことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_ears(tmp_path, mask_time_prob=0.9, mask_time_length=2)
    model = build_model(ears_spec(tmp_path)).train()
    first, second = (model(audio=sound())["features"] for _ in range(2))
    assert torch.equal(first, second)
    first.square().mean().backward()
    slopes = [value.grad for name, value in model.named_parameters()
              if "attention" in name]
    assert slopes and all(slope is not None for slope in slopes)


def counted(model: Any) -> list[int]:
    """
    音のモデルが一度に計算した件数を, 計算するたびに書き足す並びを返す関数

    Parameters
    ----------
    model: Any
        組み立てたモデル

    Returns
    ----------
    counts: list[int]
        件数の並び
    """
    counts: list[int] = []
    model.nodes["ears"].body.register_forward_pre_hook(
        lambda _, given, named: counts.append(len(next(iter(named.values())))),
        with_kwargs=True
    )

    return counts


@pytest.mark.parametrize("kind, seconds", [
    # whisper は 1 秒の音も 2 秒にそろえるので, 2 秒の音と同じ分け方になる
    ("hubert", 2), ("bert", 2), ("whisper", 1)
])
def test_many_sounds_are_computed_in_groups(
    tmp_path: Path, monkeypatch: Any, kind: str, seconds: int
) -> None:
    """
    勾配の要らない計算では, 決めた長さを超えないように何件かずつ計算し, 1 件ずつ
    計算したときと同じ特徴を件の順に返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: Any
        差し替え
    kind: str
        モデルの種類
    seconds: int
        渡す音の長さ

    Returns
    ----------
    None
    """
    save_ears(tmp_path, kind)
    monkeypatch.setattr(AudioFeatures, "most", 4 * RATE)
    spec = ears_spec(tmp_path, seconds * RATE)
    model = build_model(spec).eval()
    loud = torch.tensor([1.0, 0.5, 0.2, 0.05, 0.8])[:, None]
    audio = sound(seconds * RATE)[[0, 1, 0, 1, 0]] * loud
    sizes = counted(model)
    with torch.no_grad():
        found = model(audio=audio)
        assert sizes == [2, 2, 1]
        alone = [model(audio=part) for part in audio.split(1)]
    for name, value in found.items():
        joined = torch.cat([item[name] for item in alone])
        assert torch.allclose(value, joined, atol=1e-5)

    # 書き出したコードも, 渡した件数に合わせて分ける
    scope: dict = {}
    exec(export_python(spec), scope)
    scope["AudioFeatures"].most = 4 * RATE
    copied = scope["Model"]().eval()
    with torch.no_grad():
        for count in (1, 2, 3, 5):
            again = copied(audio[:count])
            assert torch.allclose(again["features"],
                                  found["features"][:count], atol=1e-5)


def test_learned_sounds_are_not_split(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """
    重みも学習するときは分けず, 重みを固定すると, 学習の途中でも分けることを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: Any
        差し替え

    Returns
    ----------
    None
    """
    save_ears(tmp_path)
    monkeypatch.setattr(AudioFeatures, "most", RATE)
    model = build_model(ears_spec(tmp_path)).eval()
    sizes = counted(model)
    model(audio=sound())["features"].square().mean().backward()
    assert sizes == [2]
    fixed = model.requires_grad_(False)(audio=sound())
    assert sizes == [2, 1, 1] and not fixed["features"].requires_grad


def test_half_precision_weights(tmp_path: Path) -> None:
    """
    半分の精度で配られた重みでも, 特徴を計算できることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_ears(tmp_path, "whisper").half().save_pretrained(tmp_path)
    model = build_model(ears_spec(tmp_path)).eval()
    assert model(audio=sound())["features"].dtype == torch.float32


def test_registry(tmp_path: Path) -> None:
    """
    部品の一覧から引いたものを, 配布元の重みを読まずに設定だけから作れることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    save_ears(tmp_path)
    for path in tmp_path.glob("*.safetensors"):
        path.unlink()
    spec = get_unit("hf.AudioFeatures")
    assert [port.name for port in spec.inputs] == ["audio"]
    assert [port.name for port in spec.outputs] == ["features", "summary"]
    module = spec.builder(model_name=str(tmp_path), sampling_rate=RATE,
                          **spec.offline).eval()
    assert module(sound())["features"].shape[0] == 2
