import math
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from torch import nn, optim

from ml_modelcontrol import (
    build_model, default_spec, dump_spec, export_python
)
from test_defaults import INPUTS, OUTPUTS, run_spec, slope_and_curve
from test_screen_text import assert_screen_sentence

# 0 から 10 の間に, 値が 20 回上下する座標
WAVY = {"shape": [1], "kind": "coordinate", "low": 0, "high": 10,
        "cycles": 20}


@pytest.mark.parametrize("extra", ["", *INPUTS])
def test_every_companion(extra: str) -> None:
    """
    上下する回数を書いた座標は, どの受け取るものと一緒でも, 出力が求めた形に
    なり, 全ての重みと入力に勾配が届く

    Parameters
    ----------
    extra: str
        一緒に受け取るものの名前 (空なら座標だけ)

    Returns
    ----------
    None
    """
    inputs = {"s": WAVY, **({extra: INPUTS[extra]} if extra else {})}
    spec = default_spec(inputs, OUTPUTS, width=16, depth=2)
    model, batch, result = run_spec(spec)
    for name, item in OUTPUTS.items():
        assert list(result[name].shape) == [3, *item["shape"]]
    sum(value.square().mean() for value in result.values()).backward()
    for tensor in [*model.parameters(), *batch.values()]:
        assert tensor.grad.isfinite().all() and tensor.grad.abs().sum() > 0


def test_cycles_only_change_first_scale_and_activation() -> None:
    """
    回数を書くと, 座標を広げる部品と sin だけが変わる. 回数を書かない座標は
    広げない. 書かないか None なら, 今までと同じ定義になる
    """
    plain = {"x": {"shape": [1], "low": 0, "high": 10}, "t": {"shape": [1]}}
    outputs = {"u": {"shape": [1]}}
    tanh = default_spec(plain, outputs)
    empty = {name: {**item, "cycles": None} for name, item in plain.items()}
    assert default_spec(empty, outputs) == tanh

    spec = default_spec({**plain, "x": WAVY}, outputs)
    nodes = spec["nodes"]
    assert nodes.pop("x_cycles")["unit"] == "op.Scale"
    assert "t_cycles" not in nodes
    assert {node["unit"] for node in nodes.values()} == {
        "op.Rescale", "op.Standardize", "op.Concat", "nn.Linear", "op.Sine"
    }
    assert [*nodes] == [*tanh["nodes"]]
    assert "x (座標、範囲 0〜10、上下する回数 20)" in spec["description"]
    assert_screen_sentence(spec["description"])

    # 出すものの範囲と一緒にも書ける
    ranged = default_spec({**plain, "x": WAVY},
                          {"u": {"shape": [1], "low": -5, "high": 5}})
    assert ranged["nodes"].pop(ranged["outputs"]["u"])["unit"] == "op.ToRange"
    ranged["nodes"].pop("x_cycles")
    assert nodes.pop("u_unstandard")["params"] == {"inverse": True}
    assert ranged["nodes"] == nodes


def test_first_layer_moves_as_many_times() -> None:
    """
    最初の層の sin は, 重みが 1 なら, 座標が端から端まで動く間に, 書いた回数
    だけ上下する
    """
    spec = default_spec({"x": WAVY}, {"u": {"shape": [1]}}, width=1, depth=1)
    model = build_model(spec, seed=0)
    with torch.no_grad():
        for name, value in model.named_parameters():
            value.fill_(0.0 if name.endswith("bias") else 1.0)
        x = torch.linspace(0, 10, 4001).unsqueeze(1)
        wave = model(x=x)

    # 回数 k の波は sin(pi k s) (s は -1 から 1 に直した座標)
    assert torch.allclose(wave, torch.sin(math.pi * 20 * (x / 5 - 1)),
                          atol=1e-3)


def test_tiny_cycles_keep_coordinate() -> None:
    """
    とても小さい回数を書いても, 掛ける数が 0 に丸まらず, 座標が残る
    """
    spec = default_spec({"x": {**WAVY, "cycles": 1e-9}}, {"u": {"shape": [1]}})
    factor = spec["nodes"]["x_cycles"]["params"]["factor"]
    assert factor == pytest.approx(math.pi * 1e-9 / 2.5, rel=1e-5)


def test_derivatives_and_code() -> None:
    """
    2 回微分した値が消えず, NumPy の数で書いた回数も YAML に残り, 書き出した
    コードでも同じ値になる
    """
    given = {**WAVY, "cycles": np.float32(2.5)}
    spec = yaml.safe_load(dump_spec(
        default_spec({"x": given}, {"u": {"shape": [1]}}, width=16)
    ))
    model = build_model(spec, seed=0).double()
    batch = {"x": torch.rand(6, 1, dtype=torch.float64) * 10}
    slope, curve = slope_and_curve(model, batch, "x")
    assert (slope != 0).all() and (curve != 0).all()

    space: dict = {}
    code = export_python(spec)
    assert "from ml_modelcontrol" not in code
    exec(code, space)
    copied = space["Model"]().double()
    copied.load_state_dict(model.state_dict())
    assert torch.allclose(copied(**batch), model(**batch))


def test_learn_fine_wave() -> None:
    """
    0 から 10 の間に 20 回上下する波を, 回数を書くと学べ, 書かないと同じ更新
    の回数では学べない
    """
    grid = torch.linspace(0, 10, 513).unsqueeze(1)
    wave = torch.sin(4 * math.pi * grid) * torch.exp(-grid / 10)
    errors = []
    for cycles in (None, 20):
        spec = default_spec({"x": {**WAVY, "cycles": cycles}},
                            {"u": {"shape": [1]}})
        model = build_model(spec, seed=0)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(500):
            loss = nn.MSELoss()(model(x=grid), wave)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            errors.append(((model(x=grid) - wave).norm() / wave.norm()).item())

    assert errors[0] > 0.8 and errors[1] < 0.1


@pytest.mark.parametrize("inputs, message", [
    ({"x": {"shape": [4], "cycles": 3}}, "kind を coordinate に"),
    ({"x": {"shape": [1], "cycles": 0}}, r"\(山と谷の 1 組で 1 回\) を、0 より"),
    ({"x": {"shape": [1], "cycles": -2}}, "0 より大きい数"),
    ({"x": {"shape": [1], "cycles": math.inf}}, "0 より大きい数"),
    ({"x": {"shape": [1], "cycles": math.nan}}, "0 より大きい数"),
    ({"x": {"shape": [1], "cycles": True}}, "0 より大きい数"),
    ({"x": {"shape": [1], "cycles": "20"}}, "0 より大きい数"),
    ({"x": {"shape": [2], "kind": "coordinate", "cycles": [1, 2]}},
     "0 より大きい数"),
    ({"x": {"shape": [1], "cycle": 3}}, "座標なら low、high と cycles も書け"),
    ({"x": {"shape": [1], "kind": "coordinate", "cycles": 3},
      "w": {"shape": [4], "complex": True}}, "複素数を受け取るモデル"),
])
def test_unreadable_cycles(inputs: dict[str, Any], message: str) -> None:
    """
    読めない回数と, 使えない組み合わせを, 直し方の分かる文で断る

    Parameters
    ----------
    inputs: dict[str, Any]
        受け取るもの
    message: str
        エラーの文に入る言葉

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=message) as error:
        default_spec(inputs, {"u": {"shape": [1]}})
    assert_screen_sentence(str(error.value))


def test_cycles_are_not_for_outputs() -> None:
    """
    出すものに上下する回数を書くと, 座標の方に書くように伝える
    """
    with pytest.raises(ValueError, match="u には、cycles.*座標の方に") as error:
        default_spec({"x": WAVY}, {"u": {"shape": [1], "cycles": 3}})
    assert_screen_sentence(str(error.value))
