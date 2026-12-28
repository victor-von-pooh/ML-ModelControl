from typing import Any

import pytest
import torch

from ml_modelcontrol import build_model, default_spec, export_python
from test_screen_text import assert_screen_sentence


def wave(length: int = 64, channels: int = 1) -> dict[str, Any]:
    """
    端がつながる波形 1 つの書き方を返す関数

    Parameters
    ----------
    length: int = 64
        格子の点の数
    channels: int = 1
        チャンネルの数

    Returns
    ----------
    item: dict[str, Any]
        default_spec の受け取るものに書く辞書
    """
    item = {"shape": [channels, length], "kind": "wave", "periodic": True}

    return item


OUTPUT = {"u": {"shape": [1, 64], "kind": "wave"}}


@pytest.mark.parametrize("sizes", [(64,), (16, 24), (8, 8, 8)])
def test_other_resolution(sizes: tuple[int, ...]) -> None:
    """
    1 次元から 3 次元の格子で, 学習と違う細かさを入れると同じ細かさが出て,
    全ての重みに勾配が届く

    Parameters
    ----------
    sizes: tuple[int, ...]
        学習の細かさ

    Returns
    ----------
    None
    """
    kind = {1: "wave", 2: "image", 3: "grid"}[len(sizes)]
    item = {"shape": [2, *sizes], "kind": kind, "periodic": True}
    spec = default_spec(
        {"a": item}, {"u": {"shape": [3, *sizes], "kind": kind}}, width=8
    )
    model = build_model(spec, seed=0)
    for scale in (1, 2):
        batch = torch.randn(2, 2, *(size * scale for size in sizes))
        result = model(a=batch)
        assert result.shape == (2, 3, *batch.shape[2:])
    result.square().mean().backward()
    assert all(tensor.grad.abs().sum() > 0 for tensor in model.parameters())


def test_shift_and_finer_grid() -> None:
    """
    端がつながるので, 入力をずらすと出力も同じだけずれる. 2 倍に細かくした入
    力の出力は, 1 つおきの点で, 学習の細かさの出力と同じになる
    """
    spec = default_spec({"a": wave()}, OUTPUT, width=8)
    model = build_model(spec, seed=0).double().eval()
    values = torch.randn(2, 1, 64, dtype=torch.float64)
    with torch.no_grad():
        result = model(a=values)
        shifted = model(a=values.roll(10, dims=2))
        torch.testing.assert_close(shifted, result.roll(10, dims=2))
        fine = torch.stack(
            [values, (values + values.roll(-1, dims=2)) / 2], dim=3
        ).flatten(2)
        torch.testing.assert_close(model(a=fine)[..., ::2], result)


def test_several_inputs_limits_and_export() -> None:
    """
    複数の格子を受け取り, 出すものの範囲を書いても組める. 書き出したコードは
    同じ値を出し, 説明の文に端がつながることを書く
    """
    spec = default_spec(
        {"a": wave(), "f": wave(channels=2)},
        {"u": {"shape": [1, 64], "kind": "wave", "low": 0, "high": 10}},
        width=8
    )
    assert "端がつながる" in spec["description"]
    assert_screen_sentence(spec["description"])
    model = build_model(spec, seed=0).eval()
    batch = {"a": torch.randn(2, 1, 128), "f": torch.randn(2, 2, 128)}
    namespace: dict[str, Any] = {}
    exec(export_python(spec, class_name="Model"), namespace)
    copied = namespace["Model"]().eval()
    copied.load_state_dict(model.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(copied(**batch), model(**batch))


@pytest.mark.parametrize("inputs, outputs, words", [
    ({"a": wave(), "f": {"shape": [1, 64], "kind": "wave"}}, OUTPUT,
     "periodic がありません"),
    ({"a": wave()}, {"u": {"shape": [1]}}, "実数の波形、画像、格子"),
    ({"a": wave(32)}, OUTPUT, "空間の大きさ"),
    ({"a": wave(2)}, {"u": {"shape": [1, 2], "kind": "wave"}}, "4 以上"),
    ({"a": {**wave(), "periodic": "yes"}}, OUTPUT, "true か false"),
    ({"a": {**wave(), "complex": True}}, OUTPUT, "実数の波形、画像、格子"),
])
def test_refused(inputs: dict, outputs: dict, words: str) -> None:
    """
    組めない書き方は, 理由と直し方の文で断る

    Parameters
    ----------
    inputs: dict
        受け取るもの
    outputs: dict
        出すもの
    words: str
        エラーの文にある言葉

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=words) as error:
        default_spec(inputs, outputs)
    assert_screen_sentence(str(error.value))
