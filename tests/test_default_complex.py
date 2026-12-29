import math

import pytest
import torch
from torch import nn, optim

from ml_modelcontrol import (
    build_model, default_spec, export_python, validate
)
from test_defaults import INPUTS, OUTPUTS
from test_screen_text import assert_screen_sentence

# 複素数にできるもの (座標のほかの全て)
WAVES = [name for name, item in INPUTS.items()
         if item.get("kind") != "coordinate"]


def as_waves(items: dict, names: list[str]) -> dict:
    """
    受け取るものか出すものを, 複素数の値にする関数

    Parameters
    ----------
    items: dict
        名前ごとの shape と kind
    names: list[str]
        複素数にするものの名前

    Returns
    ----------
    waves: dict
        選んだものに complex を足した辞書
    """
    waves = {name: {**items[name], "complex": True} for name in names}

    return waves


def run_waves(
    spec: dict, axes: tuple[int, ...] = (3,)
) -> tuple[nn.Module, dict, dict]:
    """
    定義を確かめて組み立て, 名前を付けて 1 回計算する関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    axes: tuple[int, ...] = (3,)
        バッチの大きさと, その前に足す軸

    Returns
    ----------
    model: nn.Module
        組み立てたモデル
    batch: dict
        入力の名前ごとの乱数の値 (勾配を持つ)
    result: dict
        出力の名前ごとの値
    """
    assert validate(spec) == []
    model = build_model(spec, seed=0)
    batch = {
        name: torch.randn(
            *axes, *item["shape"][1:], requires_grad=True,
            dtype=getattr(torch, item.get("dtype", "float32"))
        ) for name, item in spec["inputs"].items()
    }
    result = model(**batch)
    if not isinstance(result, dict):
        result = {next(iter(spec["outputs"])): result}

    return model, batch, result


@pytest.mark.parametrize("sides", ["both", "input", "output"])
@pytest.mark.parametrize("name", WAVES)
def test_every_pair(name: str, sides: str) -> None:
    """
    受け取るもの, 出すもの, 両方のどれを複素数にしても, 出力が求めた形と数の
    種類になり, 全ての重みと入力に勾配が届く

    Parameters
    ----------
    name: str
        受け取るものの名前
    sides: str
        複素数にする側

    Returns
    ----------
    None
    """
    # 1 つだけのときと, 実数の座標, 画像, 数の並びも一緒に受け取るとき
    given = as_waves(INPUTS, [name]) if sides != "output" else {
        name: INPUTS[name]
    }
    more = {
        "t": {"shape": [1], "kind": "coordinate", "low": 0, "high": 9},
        "picture": INPUTS["image"], "extra": INPUTS["numbers"],
        "cloud": INPUTS["points"]
    }
    outputs = as_waves(OUTPUTS, list(OUTPUTS)) if sides != "input" else OUTPUTS
    for inputs in (given, {**given, **more}):
        for wanted in [*([key] for key in OUTPUTS), list(OUTPUTS)]:
            spec = default_spec(inputs, {key: outputs[key] for key in wanted},
                                width=16, depth=2)
            model, batch, result = run_waves(spec)
            for key in wanted:
                assert list(result[key].shape) == [3, *OUTPUTS[key]["shape"]]
                assert result[key].is_complex() == (sides != "input")
            sum(value.abs().square().mean()
                for value in result.values()).backward()
            tensors = {**dict(model.named_parameters()), **batch}
            for label, tensor in tensors.items():
                assert tensor.grad is not None, (wanted, label)
                assert tensor.grad.isfinite().all(), (wanted, label)
                assert tensor.grad.abs().sum() > 0, (wanted, label)


def test_weights_are_complex_for_waves() -> None:
    """
    複素数を受け取るモデルは, 途中の重みも複素数にする. 複素数を出すだけのモ
    デルは, 途中の重みを実数のままにする
    """
    wave = as_waves(INPUTS, ["image"])
    made = as_waves(OUTPUTS, ["same_image", "values"])
    inner = build_model(default_spec(wave, made))
    assert all(value.is_complex() for value in inner.parameters())
    outer = build_model(default_spec({"x": INPUTS["x"]}, made))
    assert not any(value.is_complex() for value in outer.parameters())


def test_levels_stay_for_waves() -> None:
    """
    複素数を受け取るモデルは, 位置の数が少なくても段の幅を広げず, 段の中の残差
    の畳み込みも足さない
    """
    field = {"shape": [1, 8, 8], "kind": "image", "complex": True}
    nodes = default_spec({"x": field}, {"y": field})["nodes"]
    assert nodes["x_conv1"]["params"]["out_channels"] == 16
    assert not [name for name in nodes if "_refine" in name]


@pytest.mark.parametrize("sides", [
    (True, True), (True, False), (False, True)
])
def test_leading_axis(sides: tuple[bool, bool]) -> None:
    """
    数の並びと点の集まりだけなら, 複素数でも, バッチの前に軸を足して渡せる

    Parameters
    ----------
    sides: tuple[bool, bool]
        受け取るものと出すものを複素数にするか

    Returns
    ----------
    None
    """
    names, wanted = ["numbers", "single", "points"], ["values", "same_points"]
    spec = default_spec(
        as_waves(INPUTS, names) if sides[0] else {
            name: INPUTS[name] for name in names
        },
        as_waves(OUTPUTS, wanted) if sides[1] else {
            name: OUTPUTS[name] for name in wanted
        }, width=16
    )
    model, batch, result = run_waves(spec, (4, 3))
    first = model(**{name: value[1] for name, value in batch.items()})
    for name in wanted:
        assert result[name].shape == (4, 3, *OUTPUTS[name]["shape"])
        assert torch.allclose(result[name][1], first[name], atol=1e-5)


def test_second_derivative() -> None:
    """
    座標から複素数を出すモデルは, 実部も虚部も座標で 2 回微分できる
    """
    spec = default_spec({"x": INPUTS["x"], "t": INPUTS["x"]},
                        as_waves(OUTPUTS, ["value"]), width=16)
    _, batch, result = run_waves(spec)
    for part in (result["value"].real, result["value"].imag):
        slope = torch.autograd.grad(part.sum(), batch["x"],
                                    create_graph=True)[0]
        curve = torch.autograd.grad(slope.sum(), batch["x"],
                                    retain_graph=True)[0]
        assert curve.isfinite().all() and (curve != 0).all()


def test_learn_with_silent_wave() -> None:
    """
    音源の振幅がちょうど 0 の件が混ざっていても, 音源と位置から音の波を求める
    式 (出力を位置で 2 回微分する) を学べる. 重みの勾配は nan や無限大になら
    ない
    """
    # d2p/dx2 + 4 p = -s. 振幅 s が 0 の件と, 0 でない件 (それぞれ 9 か所)
    spec = default_spec(
        {"x": {"shape": [1], "kind": "coordinate", "low": -1, "high": 1},
         "s": {"shape": [1], "complex": True}},
        {"p": {"shape": [1], "complex": True}}, width=16
    )
    model = build_model(spec, seed=0)
    optimizer = optim.Adam(model.parameters(), lr=5e-3)
    grid = torch.linspace(-1, 1, 9).repeat(2).unsqueeze(1).requires_grad_()
    source = torch.tensor([0, 1 + 1j]).repeat_interleave(9).unsqueeze(1)
    losses = []
    for _ in range(100):
        wave = model(x=grid, s=source)
        curve = torch.complex(*(
            torch.autograd.grad(
                torch.autograd.grad(part.sum(), grid, create_graph=True)[0]
                .sum(), grid, create_graph=True
            )[0] for part in (wave.real, wave.imag)
        ))
        loss = (curve + 4 * wave + source).abs().square().mean()
        losses.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        assert all(weight.grad.abs().isfinite().all()
                   for weight in model.parameters())
        optimizer.step()

    assert losses[-1] < 0.1 * losses[0]


def test_description_and_code() -> None:
    """
    定義の説明に複素数の値だと書き, 入力の dtype を複素数にする. コードも書
    き出せる
    """
    spec = default_spec(as_waves(INPUTS, ["image"]),
                        as_waves(OUTPUTS, ["same_image"]))
    assert "image (複素数の画像 3 × 17 × 40)" in spec["description"]
    assert "same_image (複素数の画像 1 × 17 × 40)" in spec["description"]
    assert_screen_sentence(spec["description"])
    assert spec["inputs"]["image"]["dtype"] == "complex64"
    assert "complex.Conv2d" in str(spec) and export_python(spec)


def test_single_wave_is_not_coordinate() -> None:
    """
    種類を省いた数 1 つの入力は座標とみなすが, 複素数なら数の並びとみなす
    """
    spec = default_spec({"x": {"shape": [1], "complex": True}},
                        {"y": {"shape": [1]}})
    assert "x (複素数の並び)" in spec["description"]


def test_learn_mixed_waves() -> None:
    """
    混ざった電波から元の電波を, 複素数の定義のまま学べる. 位相まで合わないと
    ずれは小さくならない
    """
    torch.manual_seed(0)
    mix = torch.eye(4) + 0.5 * torch.randn(4, 4, dtype=torch.complex64)
    shape = {"shape": [4], "complex": True}
    model = build_model(default_spec({"y": shape}, {"s": shape}), seed=0)
    optimizer = optim.Adam(model.parameters(), lr=3e-3)
    gaps = []
    for _ in range(801):
        wave = torch.randn(256, 4, dtype=torch.complex64)
        gap = (model(y=wave @ mix) - wave).abs().square().mean()
        gaps.append(gap.item())
        optimizer.zero_grad()
        gap.backward()
        optimizer.step()

    assert gaps[-1] < 0.05 * min(gaps[0], 1.0)


def test_learn_wave_function() -> None:
    """
    座標から複素数を出すモデルが, 正解のデータ無しで, 複素数の方程式を解ける
    """
    # du/dx = i pi u, u(0) = 1. 解は exp(i pi x)
    spec = default_spec({"x": {"shape": [1]}},
                        {"u": {"shape": [1], "complex": True}}, width=32)
    model = build_model(spec, seed=0)
    optimizer = optim.Adam(model.parameters(), lr=5e-3)
    grid = torch.linspace(0, 1, 32).unsqueeze(1).requires_grad_()
    for _ in range(500):
        u = model(x=grid)
        slope = torch.complex(*(
            torch.autograd.grad(part.sum(), grid, create_graph=True)[0]
            for part in (u.real, u.imag)
        ))
        loss = ((slope - 1j * math.pi * u).abs().square().mean()
                + 10 * (u[0] - 1).abs().square().mean())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    answer = torch.exp(1j * math.pi * grid.detach())

    assert (model(x=grid) - answer).abs().max() < 0.1


@pytest.mark.parametrize("inputs, outputs, message", [
    ({"x": {"shape": [1], "kind": "coordinate", "complex": True}},
     {"u": {"shape": [1]}}, "kind を vector に"),
    ({"x": {"shape": [4], "complex": "はい"}}, {"u": {"shape": [1]}},
     "true か false"),
    ({"x": {"shape": [4]}}, {"u": {"shape": [1], "complex": 1}},
     "true か false"),
    ({"x": {"shape": [4], "size": 2}}, {"u": {"shape": [1]}},
     "複素数なら complex も書けます"),
    ({"x": {"shape": [1], "complex": True, "low": 0, "high": 1}},
     {"u": {"shape": [1]}}, "low と high を書けません"),
])
def test_unreadable_waves(inputs: dict, outputs: dict, message: str) -> None:
    """
    複素数の書き方の間違いを, 直し方の分かる文で断る

    Parameters
    ----------
    inputs: dict
        受け取るもの
    outputs: dict
        出すもの
    message: str
        エラーの文に入る言葉

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=message) as error:
        default_spec(inputs, outputs)
    assert_screen_sentence(str(error.value))
