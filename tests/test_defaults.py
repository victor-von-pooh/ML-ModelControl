import copy
import itertools
import math
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml
from torch import nn, optim

from ml_modelcontrol import (
    KIND_NAMES, build_model, default_spec, dump_spec, export_python, load_spec,
    validate
)
from ml_modelcontrol.validate import EXPORT_NAMES
from test_screen_text import assert_screen_sentence

# 受け取るものの例. 縦と横が違う形, 割り切れない大きさ, 縮める所の無い小さな
# 形, 数 1 つを (バッチ,) で渡す形を含む
INPUTS = {
    "numbers": {"shape": [5]},
    "single": {"shape": []},
    "x": {"shape": [1], "kind": "coordinate"},
    "image": {"shape": [3, 17, 40]},
    "wave": {"shape": [2, 100]},
    "series": {"shape": [30, 4]},
    "plane": {"shape": [2, 3, 3], "kind": "grid"},
    "volume": {"shape": [1, 5, 6, 9]},
    "points": {"shape": [20, 3], "kind": "points"},
}

# 出すものの例. 入力と同じ大きさ, 入力より小さい大きさと大きい大きさを含む
OUTPUTS = {
    "values": {"shape": [4]},
    "value": {"shape": []},
    "same_image": {"shape": [1, 17, 40]},
    "small_image": {"shape": [2, 5, 3]},
    "large_image": {"shape": [1, 45, 20]},
    "long_wave": {"shape": [1, 300]},
    "same_series": {"shape": [30, 2]},
    "volume_out": {"shape": [2, 7, 8, 5]},
    "same_points": {"shape": [20, 2], "kind": "points"},
    "new_points": {"shape": [11, 3], "kind": "points"},
}

# 受け取るものの組 (1 つと 2 つの全てと, 全てを一緒に)
MIXES = [
    *itertools.combinations(INPUTS, 1), *itertools.combinations(INPUTS, 2),
    tuple(INPUTS)
]


def run_spec(spec: dict, count: int = 3) -> tuple[nn.Module, dict, dict]:
    """
    定義を確かめて組み立て, 名前を付けて 1 回計算する関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    count: int = 3
        バッチの大きさ (定義の例の 2 と違う大きさ)

    Returns
    ----------
    model: nn.Module
        組み立てたモデル
    batch: dict
        入力の名前ごとの乱数の値 (勾配を持つ)
    result: dict
        出力の名前ごとの値
    """
    # 注意も出ない定義
    assert validate(spec) == []
    model = build_model(spec, seed=0)
    batch = {
        name: torch.randn(count, *item["shape"][1:], requires_grad=True)
        for name, item in spec["inputs"].items()
    }
    result = model(**batch)
    if not isinstance(result, dict):
        result = {next(iter(spec["outputs"])): result}

    return model, batch, result


@pytest.mark.parametrize("names", MIXES, ids="-".join)
def test_every_pair(names: tuple[str, ...]) -> None:
    """
    受け取るものと出すもののどの組でも, 定義の検査を通り, 出力が求めた形に
    なり, 全ての重みと入力に勾配が届くことを確かめる関数

    Parameters
    ----------
    names: tuple[str, ...]
        受け取るものの名前

    Returns
    ----------
    None
    """
    # 出すものを 1 つずつと, 全てを一緒に
    inputs = {name: INPUTS[name] for name in names}
    for wanted in [*([name] for name in OUTPUTS), list(OUTPUTS)]:
        outputs = {name: OUTPUTS[name] for name in wanted}
        spec = default_spec(inputs, outputs, width=16, depth=2)
        model, batch, result = run_spec(spec)
        assert {name: list(value.shape) for name, value in result.items()} == {
            name: [3, *item["shape"]] for name, item in outputs.items()
        }

        # 使わない枝と, 途中で勾配が切れる所が無い
        sum(value.square().mean() for value in result.values()).backward()
        tensors = {**dict(model.named_parameters()), **batch}
        for name, tensor in tensors.items():
            assert tensor.grad is not None, (wanted, name)
            assert tensor.grad.isfinite().all(), (wanted, name)
            assert tensor.grad.abs().sum() > 0, (wanted, name)


@pytest.mark.parametrize("inputs, outputs", [
    # 方程式の座標
    ({"x": {"shape": [1]}, "t": {"shape": [1]}}, {"u": {"shape": [1]}}),
    # 状態と行動から次の状態
    ({"state": {"shape": [4]}, "action": {"shape": [2]}},
     {"next": {"shape": [4]}}),
    # 点の集まりから, 1 件の値と点ごとの値
    ({"points": INPUTS["points"]}, {"value": {"shape": [2]}}),
    ({"points": INPUTS["points"], "force": {"shape": [2]}},
     {"moved": OUTPUTS["same_points"], "fresh": OUTPUTS["new_points"]}),
    # 行列と, 数 1 つを (バッチ,) で渡す形
    ({"matrix": {"shape": [3, 3], "kind": "vector"}, "gain": {"shape": []}},
     {"turned": {"shape": [3, 3], "kind": "vector"}, "size": {"shape": []}}),
    ({"cube": {"shape": [2, 3, 4], "kind": "vector"}},
     {"cube_out": {"shape": [4, 3, 2], "kind": "vector"}}),
], ids=["equation", "state", "points", "each_point", "matrix", "cube"])
@pytest.mark.parametrize("steps", [5, 3, 1])
def test_leading_axis(inputs: dict, outputs: dict, steps: int) -> None:
    """
    バッチの前に回数の軸を足して渡すと, 1 回ずつ渡した値を並べたものと同じ
    値と形になることを確かめる関数

    Parameters
    ----------
    inputs: dict
        受け取るもの
    outputs: dict
        出すもの
    steps: int
        回数 (3 は, バッチの大きさと同じで, 軸を取り違えてもエラーに
        ならない回数)

    Returns
    ----------
    None
    """
    model = build_model(default_spec(inputs, outputs, width=16), seed=0)
    batch = {
        name: torch.randn(steps, 3, *item["shape"])
        for name, item in inputs.items()
    }
    result = model(**batch)
    each = [
        model(**{name: value[step] for name, value in batch.items()})
        for step in range(steps)
    ]
    if len(outputs) == 1:
        result = {next(iter(outputs)): result}
        each = [{next(iter(outputs)): value} for value in each]

    for name, item in outputs.items():
        assert list(result[name].shape) == [steps, 3, *item["shape"]]
        wanted = torch.stack([value[name] for value in each])
        assert torch.allclose(result[name], wanted, atol=1e-5)


@pytest.mark.parametrize("name", [
    "image", "wave", "series", "plane", "volume", "same_image", "small_image",
    "long_wave", "same_series", "volume_out"
])
def test_leading_axis_of_field(name: str) -> None:
    """
    画像, 波形, 時系列, 格子があるときは, バッチの前に軸を足した値を, 違う形で
    返さずにエラーにすることを確かめる関数

    Parameters
    ----------
    name: str
        受け取るものか出すものの名前

    Returns
    ----------
    None
    """
    # バッチの大きさが 1 だと, 軸を取り違えた計算が通りやすい
    inputs = {"numbers": INPUTS["numbers"]}
    outputs = {"values": OUTPUTS["values"]}
    if name in INPUTS:
        inputs[name] = INPUTS[name]
    else:
        outputs[name] = OUTPUTS[name]
    model = build_model(default_spec(inputs, outputs, width=16), seed=0)
    for count in (1, 3):
        batch = {
            key: torch.randn(3, count, *item["shape"])
            for key, item in inputs.items()
        }
        with pytest.raises((RuntimeError, ValueError)):
            model(**batch)


@pytest.mark.parametrize("name", OUTPUTS)
def test_second_derivative(name: str) -> None:
    """
    どの出力も, 座標で 2 回微分した値が 0 につぶれないことを確かめる関数

    Parameters
    ----------
    name: str
        出すものの名前

    Returns
    ----------
    None
    """
    # 座標だけのときと, 画像と数の並びも一緒に受け取るとき
    for others in ([], ["image", "numbers"]):
        inputs = {key: INPUTS[key] for key in ["x", *others]}
        inputs["t"] = {"shape": [1], "kind": "coordinate"}
        spec = default_spec(inputs, {name: OUTPUTS[name]}, width=16)
        _, batch, result = run_spec(spec)
        slope = torch.autograd.grad(
            result[name].sum(), batch["x"], create_graph=True
        )[0]
        curve = torch.autograd.grad(slope.sum(), batch["x"])[0]
        assert curve.isfinite().all()
        assert (curve != 0).all()


def slope_and_curve(
    model: nn.Module, batch: dict[str, torch.Tensor], name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    モデルの出力の和を, 1 つの入力で 1 回と 2 回微分した値を返す関数

    Parameters
    ----------
    model: nn.Module
        出すものが 1 つのモデル
    batch: dict[str, torch.Tensor]
        入力の名前ごとの値
    name: str
        微分する入力の名前

    Returns
    ----------
    slope: torch.Tensor
        1 回微分した値
    curve: torch.Tensor
        2 回微分した値
    """
    value = batch[name].clone().requires_grad_()
    slope = torch.autograd.grad(
        model(**{**batch, name: value}).sum(), value, create_graph=True
    )[0]
    curve = torch.autograd.grad(slope.sum(), value)[0]

    return slope.detach(), curve


@pytest.mark.parametrize("shape", [[1], [], [2]])
def test_coordinate_range(shape: list) -> None:
    """
    範囲を書いた座標を元の値のまま渡すと, -1 から 1 に直した値を範囲の無い
    モデルに渡すのと同じ計算になり, 元の座標で 2 回微分でき, 保存した定義と
    書き出したコードでも同じ値になることを確かめる関数

    Parameters
    ----------
    shape: list
        座標の 1 件の形

    Returns
    ----------
    None
    """
    # 範囲のある x と, 範囲の無い座標と数の並びを一緒に受け取る定義
    plain = {
        "x": {"shape": shape, "kind": "coordinate"},
        "t": {"shape": [1], "kind": "coordinate"}, "a": {"shape": [3]}
    }
    ranged = {**plain, "x": {**plain["x"], "low": 20, "high": 100}}
    outputs = {"u": {"shape": [1]}}
    spec = default_spec(ranged, outputs, width=16)
    run_spec(spec)
    assert_screen_sentence(spec["description"])
    assert "範囲 20〜100" in spec["description"]

    # 重みの名前と並びは, 範囲が無いときと同じ. 範囲の無い x だけにある平均と幅
    # は, 何も変えない値のまま使う
    model = build_model(spec, seed=0).double()
    base = build_model(default_spec(plain, outputs, width=16), seed=0).double()
    with pytest.warns(UserWarning, match="x_standard の平均と幅"):
        base.load_state_dict(model.state_dict())
    raw = {
        "x": torch.rand(6, *shape, dtype=torch.float64) * 80 + 20,
        "t": torch.randn(6, 1, dtype=torch.float64),
        "a": torch.randn(6, 3, dtype=torch.float64)
    }
    fitted = {**raw, "x": (raw["x"] - 20) / 40 - 1}
    assert torch.allclose(model(**raw), base(**fitted))

    # 元の座標での微分は, 直した座標での微分に 1/40 を 1 回ごとに掛けた値
    slope, curve = slope_and_curve(model, raw, "x")
    base_slope, base_curve = slope_and_curve(base, fitted, "x")
    assert (curve != 0).all()
    assert torch.allclose(slope, base_slope / 40)
    assert torch.allclose(curve, base_curve / 40 ** 2)

    # 範囲は YAML に残り, 読み直した定義も同じ値
    saved = yaml.safe_load(dump_spec(spec))
    assert saved["nodes"]["x_range"]["params"] == {"low": 20, "high": 100}
    again = build_model(saved, seed=1).double()
    again.load_state_dict(model.state_dict())
    assert torch.equal(again(**raw), model(**raw))

    # 書き出したコードは, このライブラリが無くても同じ値と微分
    space: dict = {}
    code = export_python(spec)
    assert "from ml_modelcontrol" not in code
    exec(code, space)
    copied = space["Model"]().double()
    copied.load_state_dict(model.state_dict())
    assert torch.allclose(copied(**raw), model(**raw))
    assert torch.allclose(slope_and_curve(copied, raw, "x")[1], curve)

    # 回数の軸を足して渡しても同じ値
    steps = {name: value.unflatten(0, (2, 3)) for name, value in raw.items()}
    assert torch.allclose(model(**steps).flatten(0, 1), model(**raw))


def test_no_coordinate_range() -> None:
    """
    low と high を省くか None にすると, 今までと同じ定義になり, NumPy の数の
    範囲も YAML に書けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    outputs = {"u": {"shape": [1]}}
    plain = default_spec({"x": {"shape": [1]}}, outputs)
    empty = {"shape": [1], "low": None, "high": None}
    assert default_spec({"x": empty}, outputs) == plain
    assert not any(
        node["unit"] == "op.Rescale" for node in plain["nodes"].values()
    )

    given = {"shape": [1], "low": np.float32(0.5), "high": np.int64(3)}
    text = dump_spec(default_spec({"x": given}, outputs))
    params = yaml.safe_load(text)["nodes"]["x_range"]["params"]
    assert params == {"low": 0.5, "high": 3}


@pytest.mark.parametrize("item, limits", [
    ({"shape": []}, (100, 300)), ({"shape": [1, 16, 16]}, (0, 255)),
    ({"shape": [3]}, ([0, None, -50], [0.08, 5, 50])),
    ({"shape": [20, 2], "kind": "points"}, ([0, 100], [1, 300])),
    ({"shape": [30, 2]}, (np.zeros(2), np.array([1, 300]))),
])
def test_output_range(item: dict, limits: tuple) -> None:
    """
    出すものに範囲を書くと, 範囲の無いモデルの出力を範囲に広げた値になり,
    範囲の無いモデルの重みは黙って読めず, 定義を YAML に書けることを確かめる
    関数

    Parameters
    ----------
    item: dict
        出すものの形と種類
    limits: tuple
        範囲の下の端と上の端

    Returns
    ----------
    None
    """
    inputs = {"state": {"shape": [4]}}
    low, high = limits
    outputs = {"action": {**item, "low": low, "high": high}}
    spec = default_spec(inputs, outputs, width=16)
    model, batch, _ = run_spec(spec)
    assert_screen_sentence(spec["description"])
    assert "範囲" in spec["description"]

    # 範囲の無いモデルと, 端の無い要素を -1 と 1 とみなして広げた値
    base = build_model(default_spec(inputs, {"action": item}, width=16))
    with pytest.raises(RuntimeError, match="action_scale"):
        model.load_state_dict(base.state_dict())
    weights = {name: value for name, value in model.state_dict().items()
               if "action_range" not in name}
    with pytest.warns(UserWarning, match="action_unstandard の平均と幅"):
        base.load_state_dict(weights)
    bottom, top = (
        torch.tensor([default if None in pair else float(end)
                      for end, pair in zip(ends, zip(low, high))])
        if np.ndim(low) else torch.tensor(float(ends))
        for ends, default in ((low, -1.0), (high, 1.0))
    )
    wanted = bottom + (top - bottom) * (base(**batch) + 1) / 2
    assert torch.allclose(model(**batch), wanted, rtol=1e-4, atol=1e-4)

    saved = yaml.safe_load(dump_spec(spec))
    assert saved["nodes"]["action_range"]["unit"] == "op.ToRange"
    again = build_model(saved)
    again.load_state_dict(model.state_dict())
    assert torch.equal(again(**batch), model(**batch))


def test_no_output_range() -> None:
    """
    出すものの範囲を省くか, 全ての要素の端を None にすると, 今までと同じ定義
    になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    inputs = {"state": {"shape": [4]}}
    plain = default_spec(inputs, {"action": {"shape": [2]}})
    for low, high in ((None, None), ([None, 0], [1, None])):
        item = {"shape": [2], "low": low, "high": high}
        assert default_spec(inputs, {"action": item}) == plain


def test_learn_output_of_any_unit() -> None:
    """
    桁の違う 2 つの値を, 範囲を書くと元の単位のまま同じ回数で学べ, 書かない
    と学べないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 0 から 0.01 と, 290 から 310 に動く 2 つの正解. 誤差は範囲の幅に対する
    # 割合で, 要素ごとの loss も同じ割合にそろえる
    state = torch.linspace(-1, 1, 129).unsqueeze(1)
    low, high = torch.tensor([0.0, 290.0]), torch.tensor([0.01, 310.0])
    wave = torch.cat([torch.sin(3 * state), torch.cos(3 * state)], dim=1)
    target = low + (high - low) * (wave + 1) / 2
    errors = []
    for limits in ({}, {"low": [0, 290], "high": [0.01, 310]}):
        spec = default_spec({"state": {"shape": [1], "kind": "vector"}},
                            {"action": {"shape": [2], **limits}})
        model = build_model(spec, seed=0)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(300):
            gap = (model(state=state) - target) / (high - low)
            loss = gap.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        errors.append(float(gap.detach().abs().mean()))

    assert errors[0] > 0.2 and errors[1] < 0.02, errors


def test_learn_wide_coordinate() -> None:
    """
    0 から 100 の座標の波を, 範囲を書くと学べ, 書かないと同じ回数では
    学べないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 0 から 100 に 2 周期の sin. 誤差は正解の大きさに対する割合
    grid = torch.linspace(0, 100, 257).unsqueeze(1)
    wave = torch.sin(grid * 4 * math.pi / 100)
    errors = []
    for limits in ({}, {"low": 0, "high": 100}):
        spec = default_spec({"x": {"shape": [1], **limits}},
                            {"u": {"shape": [1]}})
        model = build_model(spec, seed=0)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(600):
            loss = nn.MSELoss()(model(x=grid), wave)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            errors.append((model(x=grid) - wave).norm() / wave.norm())

    assert errors[0] > 0.4 and errors[1] < 0.1


def test_learn_equation() -> None:
    """
    座標だけを受け取る定義が, 正解のデータ無しで方程式を解けることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # u'' = -pi^2 sin(pi x), 両端は 0. 解は sin(pi x)
    spec = default_spec({"x": {"shape": [1]}}, {"u": {"shape": [1]}}, width=32)
    model = build_model(spec, seed=0)
    optimizer = optim.Adam(model.parameters(), lr=5e-3)
    grid = torch.linspace(0, 1, 32).unsqueeze(1).requires_grad_()
    answer = torch.sin(math.pi * grid.detach())
    ends = torch.tensor([[0.0], [1.0]])
    for _ in range(400):
        u = model(x=grid)
        slope = torch.autograd.grad(u.sum(), grid, create_graph=True)[0]
        curve = torch.autograd.grad(slope.sum(), grid, create_graph=True)[0]
        loss = (
            (curve + math.pi ** 2 * answer).square().mean()
            + 10 * model(x=ends).square().mean()
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert (model(x=grid) - answer).abs().max() < 0.1


def test_learn_field_from_image_and_numbers() -> None:
    """
    画像と数の並びの両方を使わないと出せない画像を学べることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 明るさの倍率を数で渡し, 倍率を掛けた画像を出す
    torch.manual_seed(0)
    image = torch.randn(64, 1, 12, 12)
    gain = torch.rand(64, 1) * 2 - 1
    target = image * gain[:, :, None, None]
    spec = default_spec(
        {"image": {"shape": [1, 12, 12]},
         "gain": {"shape": [1], "kind": "vector"}},
        {"scaled": {"shape": [1, 12, 12]}}, width=32
    )
    model = build_model(spec, seed=0)
    optimizer = optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(60):
        loss = nn.MSELoss()(model(image=image, gain=gain), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # いつも 0 を出す場合の誤差は, 正解の 2 乗の平均
    assert loss < target.square().mean() * 0.3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_learn_moved_box(seed: int) -> None:
    """
    画像の中の箱を, 数で渡した分だけ動かした画像を, 重みの初めの値によらず学べる
    ことを確かめる関数

    Parameters
    ----------
    seed: int
        データと重みの乱数の種

    Returns
    ----------
    None
    """
    # 縦と横に -2 から 2 マス動く, 2 x 2 の箱
    torch.manual_seed(seed)
    image, target = torch.zeros(2, 256, 1, 8, 8)
    move = torch.randint(-2, 3, (256, 2))
    corner = torch.randint(2, 5, (256, 2))
    for index, (start, shift) in enumerate(zip(corner, move, strict=True)):
        for picture, (row, column) in (
            (image, start), (target, start + shift)
        ):
            picture[index, 0, row:row + 2, column:column + 2] = 1
    spec = default_spec(
        {"image": {"shape": [1, 8, 8]}, "move": {"shape": [2]}},
        {"moved": {"shape": [1, 8, 8]}}, width=32
    )
    model = build_model(spec, seed=seed)
    optimizer = optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(200):
        pick = torch.randint(256, (32,))
        loss = nn.MSELoss()(
            model(image=image[pick], move=move[pick] / 2), target[pick]
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # いつも平均の画像を出す場合の誤差は, 正解の分散くらい
    with torch.no_grad():
        error = nn.MSELoss()(model(image=image, move=move / 2), target)
    assert error < target.var() * 0.05


def field_channels(spec: dict) -> list[int]:
    """
    定義の中の段ごとの畳み込みが出すチャンネルの数を, 書いた順に返す関数

    Parameters
    ----------
    spec: dict
        モデルの定義

    Returns
    ----------
    channels: list[int]
        出すものの値を決める最後の層と, 段の中で読み直す畳み込みを除いた, チャ
        ンネルの数
    """
    channels = [
        node["params"]["out_channels"] for name, node in spec["nodes"].items()
        if node["unit"].startswith("nn.Conv")
        and not name.endswith(("_head", "_out", "_refine1", "_refine2"))
    ]

    return channels


@pytest.mark.parametrize("inputs, outputs, fine", [
    # 公開のモデルの特徴 (刻み x 特徴) は, 広げる上限まで
    ({"h": {"shape": [49, 768], "kind": "series"}},
     {"out": {"shape": [257, 126], "kind": "wave"}}, 128),
    ({"h": {"shape": [384, 12, 12], "kind": "image"}},
     {"out": {"shape": [3, 12, 12], "kind": "image"}}, 96),
    # 多くの場所で測った波形と, 出すものだけが多い形
    ({"x": {"shape": [200, 1100], "kind": "wave"}},
     {"out": {"shape": [40, 1100], "kind": "wave"}}, 50),
    ({"x": {"shape": [1, 1100], "kind": "wave"}},
     {"out": {"shape": [257, 1100], "kind": "wave"}}, 64),
    # 位置が多ければ, width まで
    ({"x": {"shape": [300, 4100], "kind": "wave"}},
     {"out": {"shape": [1, 4100], "kind": "wave"}}, 64),
])
def test_many_channels_widen(inputs: dict, outputs: dict, fine: int) -> None:
    """
    チャンネルの数が多い入力か出力では, 一番細かい段を広げ, それより細い段を
    作らないことを確かめる関数

    Parameters
    ----------
    inputs: dict
        受け取るもの
    outputs: dict
        出すもの
    fine: int
        一番細かい段のチャンネルの数

    Returns
    ----------
    None
    """
    spec = default_spec(inputs, outputs)
    channels = field_channels(spec)
    assert channels[0] == fine and min(channels) == fine
    assert max(channels) == max(64, fine)
    _, _, result = run_spec(spec)
    assert list(result["out"].shape) == [3, *outputs["out"]["shape"]]


@pytest.mark.parametrize("inputs, outputs, channels", [
    # 境目 (width の 64 を超えても, 1/4 が 16 のうちは同じ)
    *(({"x": {"shape": [count, 32, 32]}}, {"out": {"shape": [count, 32, 32]}},
       [16, 32, 64, 64, 64, 32, 16]) for count in (1, 64, 67)),
    # 畳み込みで読まない値の数は, 段の幅を変えない
    ({"x": {"shape": [1, 32, 32]}, "z": {"shape": [768]}},
     {"out": {"shape": [1, 32, 32]}}, [16, 32, 64, 64, 64, 32, 16]),
    # 近くの点だけを見る形と, 端がつながる形は, 初めから全ての段が width
    ({"x": {"shape": [768, 40], "kind": "wave", "near": 1}},
     {"out": {"shape": [768, 40], "kind": "wave"}}, [64] * 3),
    ({"x": {"shape": [768, 40], "kind": "wave", "periodic": True}},
     {"out": {"shape": [768, 40], "kind": "wave"}}, [64] * 4),
])
def test_few_channels_stay(
    inputs: dict, outputs: dict, channels: list[int]
) -> None:
    """
    チャンネルの数が少ないときと, 畳み込みで縮めながら読まない形では, 段の幅
    を変えないことを確かめる関数

    Parameters
    ----------
    inputs: dict
        受け取るもの
    outputs: dict
        出すもの
    channels: list[int]
        畳み込みが出すチャンネルの数

    Returns
    ----------
    None
    """
    assert field_channels(default_spec(inputs, outputs)) == channels


@pytest.mark.parametrize("sizes, fine", [
    # 縮めた潜在表現と, 短い時系列の長さは, width まで
    ([8, 8], 64), ([40], 64), ([16, 16], 32), ([20, 30], 21),
    # 境目 (1,024) から先は, width の 1/4
    ([32, 32], 16), ([2048], 16),
])
def test_few_cells_widen(sizes: list[int], fine: int) -> None:
    """
    位置の数が少ないほど一番細かい段を広げることと, 位置を残して出さない課題
    では広げないことを確かめる関数

    Parameters
    ----------
    sizes: list[int]
        空間の大きさ
    fine: int
        一番細かい段のチャンネルの数

    Returns
    ----------
    None
    """
    field = {"shape": [4, *sizes], "kind": "wave" if len(sizes) == 1 else
             "image"}
    assert field_channels(default_spec({"x": field}, {"y": field}))[0] == fine
    labeled = default_spec({"x": field}, {"label": {"shape": [5]}})
    assert field_channels(labeled)[0] == 16


def test_small_cubes_stay() -> None:
    """
    3 次元の格子は, 位置の数が少なくても広げないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    cube = {"shape": [1, 8, 8, 8]}
    assert field_channels(default_spec({"x": cube}, {"y": cube}))[0] == 16


@pytest.mark.parametrize("inputs, outputs, found", [
    # 位置を残して出す課題は, 細かい順の段と, 広げる段の全て
    ({"x": {"shape": [1, 16, 16]}}, {"y": {"shape": [1, 16, 16]}},
     ["x_conv1", "x_conv2", "x_conv3", "y_merge1", "y_merge2"]),
    ({"x": {"shape": [16, 2]}, "z": {"shape": [3]}}, {"y": {"shape": [16, 1]}},
     ["x_swap_conv1", "x_swap_conv2", "x_swap_conv3", "y_merge1",
      "y_merge2"]),
    # 位置の多い段は, 畳み込みで読み直さない
    ({"x": {"shape": [1, 16500], "kind": "wave"}},
     {"y": {"shape": [1, 16500], "kind": "wave"}},
     [*(f"x_conv{index}" for index in range(2, 10)),
      *(f"y_merge{index}" for index in range(1, 8))]),
    # 3 次元の格子, 数やクラスを出す, 数から画像を出す, 座標の式, 近くだけを見
    # る, 端がつながる, 点の集まりは, 段に畳み込みを足さない (複素数は, 複素数
    # の形のテストで確かめる)
    ({"x": {"shape": [1, 8, 8, 8]}}, {"y": {"shape": [1, 8, 8, 8]}}, []),
    ({"x": {"shape": [1, 16, 16]}}, {"label": {"shape": [5]}}, []),
    ({"z": {"shape": [8]}}, {"y": {"shape": [1, 16, 16]}}, []),
    ({"t": {"shape": [1], "kind": "coordinate"}}, {"u": {"shape": [1]}}, []),
    ({"x": {"shape": [1, 16, 16], "near": 1}}, {"y": {"shape": [1, 16, 16]}},
     []),
    ({"x": {"shape": [1, 16, 16], "periodic": True}},
     {"y": {"shape": [1, 16, 16]}}, []),
    ({"p": {"shape": [16, 3], "kind": "points"}},
     {"q": {"shape": [16, 3], "kind": "points"}}, []),
])
def test_refined_levels(
    inputs: dict, outputs: dict, found: list[str]
) -> None:
    """
    残差の畳み込みを足す段と, 足さない形を確かめる関数

    Parameters
    ----------
    inputs: dict
        受け取るもの
    outputs: dict
        出すもの
    found: list[str]
        残差の畳み込みを足した段の, 畳み込みのノードの名前

    Returns
    ----------
    None
    """
    spec = default_spec(inputs, outputs)
    assert [name.removesuffix("_refine2") for name in spec["nodes"]
            if name.endswith("_refine2")] == found
    run_spec(spec)


@pytest.mark.parametrize("inputs, outputs, found", [
    # 数の並びも座標も, 縮める段と広げる段の全てに足す
    ({"x": {"shape": [1, 16, 16]}, "z": {"shape": [3]}},
     {"y": {"shape": [1, 16, 16]}},
     ["x_conv1", "x_conv2", "x_conv3", "y_merge1", "y_merge2"]),
    ({"x": {"shape": [16, 2]}, "z": {"shape": [3]},
      "t": {"shape": [], "kind": "coordinate", "low": 0, "high": 9}},
     {"y": {"shape": [16, 1]}},
     ["x_swap_conv1", "x_swap_conv2", "x_swap_conv3", "y_merge1",
      "y_merge2"]),
    # 数を受け取らない課題と, 位置を残して出さない課題では足さない
    ({"x": {"shape": [1, 16, 16]}}, {"y": {"shape": [1, 16, 16]}}, []),
    ({"x": {"shape": [1, 16, 16]}, "z": {"shape": [3]}},
     {"label": {"shape": [5]}}, []),
    # 3 次元の格子は, 段の畳み込みを足さないので, 一番粗い段だけに渡す
    ({"x": {"shape": [1, 8, 8, 8]}, "z": {"shape": [3]}},
     {"y": {"shape": [1, 8, 8, 8]}}, []),
])
def test_numbers_reach_levels(
    inputs: dict, outputs: dict, found: list[str]
) -> None:
    """
    数の並びと座標を足す段を確かめる関数

    Parameters
    ----------
    inputs: dict
        受け取るもの
    outputs: dict
        出すもの
    found: list[str]
        数を足した段の, 畳み込みのノードの名前

    Returns
    ----------
    None
    """
    spec = default_spec(inputs, outputs)
    assert [name.removesuffix("_told_add") for name in spec["nodes"]
            if name.endswith("_told_add")] == found
    run_spec(spec)


def test_point_order() -> None:
    """
    点の集まりの並び順を変えても 1 件の値は変わらず, 点ごとの値は点と一緒に
    並び替わることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    spec = default_spec(
        {"points": INPUTS["points"]},
        {"value": {"shape": [2]}, "each": {"shape": [20, 3]}}, width=16
    )
    model, batch, result = run_spec(spec)
    order = torch.randperm(20)
    moved = model(points=batch["points"][:, order])

    assert torch.allclose(moved["value"], result["value"], atol=1e-5)
    assert torch.allclose(moved["each"], result["each"][:, order], atol=1e-5)


def test_guess_kinds() -> None:
    """
    省いた種類を, 形と受け取るものから決めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 説明に出る種類の呼び名で比べる
    cases = [
        ({"x": [1], "t": []}, {"u": [1]}, "座標", "数の並び"),
        ({"x": [1], "a": [8]}, {"u": [1]}, "数の並び", "数の並び"),
        ({"x": [2, 90]}, {"u": [1, 90]}, "波形", "波形"),
        ({"x": [90, 2]}, {"u": [24, 90]}, "時系列", "波形"),
        ({"x": [24, 90]}, {"u": [1, 45]}, "波形", "波形"),
        ({"x": [90, 24]}, {"u": [90, 200]}, "時系列", "時系列"),
        ({"x": [3, 8, 8]}, {"u": [1, 4, 8, 8]}, "画像", "格子"),
    ]
    for inputs, outputs, received, produced in cases:
        spec = default_spec(
            {name: {"shape": shape} for name, shape in inputs.items()},
            {name: {"shape": shape} for name, shape in outputs.items()}
        )
        text = spec["description"]
        assert_screen_sentence(text)
        assert f"x ({received}" in text
        assert f"u ({produced}" in text


def test_spec_is_plain() -> None:
    """
    定義を YAML で保存して読み直しても同じで, 渡した形を書き換えず, 書き出した
    Python のコードも同じ計算をすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # タプルや NumPy の数が残ると, YAML に書けない
    inputs, outputs = copy.deepcopy(INPUTS), copy.deepcopy(OUTPUTS)
    spec = default_spec(inputs, outputs, width=16)
    assert (inputs, outputs) == (INPUTS, OUTPUTS)
    assert load_spec(yaml.safe_load(dump_spec(spec))) == load_spec(spec)

    # 書き出したコードに同じ重みを入れて計算
    model, batch, result = run_spec(spec)
    space: dict = {}
    exec(export_python(spec, class_name="Starter"), space)
    copied = space["Starter"]()
    copied.load_state_dict(model.state_dict())
    for name, value in copied(**batch).items():
        assert torch.allclose(value, result[name], atol=1e-5)


def test_names_never_clash() -> None:
    """
    受け取るものの名前が, 自動で付けるノードの名前と重なっても定義の検査を
    通ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    names = ["mix1", "join", "numbers", "u_head", "mix1_act"]
    spec = default_spec(
        {name: {"shape": [2]} for name in names}
        | {"u": {"shape": [1, 8, 8]}, "u_fc": {"shape": [1, 8, 8]}},
        {"u": {"shape": [1]}, "mix1": {"shape": [1, 8, 8]}}, width=16
    )
    run_spec(spec)


@pytest.mark.parametrize("name", sorted(EXPORT_NAMES))
def test_names_in_code(name: str) -> None:
    """
    モデルのコードで使う名前を, 受け取るものでは断り, 出すものでは使えることを
    確かめる関数

    Parameters
    ----------
    name: str
        モデルのコードで使う名前

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=f"{name}_input のような") as error:
        default_spec({name: {"shape": [1]}}, {"u": {"shape": [1]}})
    assert_screen_sentence(str(error.value))

    spec = default_spec({"x": {"shape": [1]}}, {name: {"shape": [1]}})
    run_spec(spec)
    assert export_python(spec)


@pytest.mark.parametrize("inputs, outputs, options, message", [
    ({}, {"u": {"shape": [1]}}, {}, "受け取るものを 1 つ以上"),
    ({"x": {"shape": [1]}}, {}, {}, "出すものを 1 つ以上"),
    ({"温度": {"shape": [1]}}, {"u": {"shape": [1]}}, {}, "英字か _ で始まり"),
    ({"x": {"shape": [1]}}, {"in": {"shape": [1]}}, {}, "予約語を除く"),
    ({"x": [1]}, {"u": {"shape": [1]}}, {}, "shape と kind"),
    ({"x": {"kind": "image"}}, {"u": {"shape": [1]}}, {}, "shape と kind"),
    ({"x": {"shape": [1], "size": 2}}, {"u": {"shape": [1]}}, {},
     "shape と kind"),
    ({"x": {"shape": [1]}}, {"u": {"shape": [1], "size": 2}}, {},
     "実数の範囲を決めるなら low と high"),
    ({"x": {"shape": [1]}}, {"u": {"shape": [1], "low": 0}}, {},
     "low と high の両方に"),
    ({"x": {"shape": [1]}},
     {"u": {"shape": [2], "complex": True, "low": 0, "high": 1}}, {},
     "u は複素数なので、low と high を書けません"),
    ({"x": {"shape": [1]}}, {"u": {"shape": [1], "low": 2, "high": 1}}, {},
     "より小さく"),
    ({"x": {"shape": [1]}},
     {"u": {"shape": [2], "low": [0, 0], "high": [1, math.inf]}}, {},
     "2 個目の要素"),
    ({"x": {"shape": [1]}},
     {"u": {"shape": [3], "low": [0, 0], "high": [1, 1]}}, {},
     "最後の数と同じ 3 個ずつ"),
    ({"x": {"shape": [1]}}, {"u": {"shape": [], "low": [0], "high": [1]}},
     {}, "数を 1 つずつ書いて"),
    ({"x": {"shape": [1]}},
     {"u": {"shape": [1, 8, 8], "low": [0] * 8, "high": [1] * 8}}, {},
     "数を 1 つずつ書いて"),
    ({"x": {"shape": [1], "low": 0}}, {"u": {"shape": [1]}}, {},
     "low と high の両方"),
    ({"x": {"shape": [1], "low": 0, "high": "1"}}, {"u": {"shape": [1]}}, {},
     "low と high の両方"),
    ({"x": {"shape": [2], "kind": "coordinate", "low": [0, 0],
            "high": [1, 1]}}, {"u": {"shape": [1]}}, {},
     "low と high の両方"),
    ({"x": {"shape": [1], "low": np.zeros(2), "high": np.ones(2)}},
     {"u": {"shape": [1]}}, {}, "low と high の両方"),
    ({"x": {"shape": [1], "low": 0, "high": math.inf}},
     {"u": {"shape": [1]}}, {}, "low と high の両方"),
    ({"x": {"shape": [1], "low": 1, "high": 1}}, {"u": {"shape": [1]}}, {},
     "より小さく"),
    ({"x": {"shape": [4], "low": 0, "high": 1}}, {"u": {"shape": [1]}}, {},
     "kind を coordinate に"),
    ({"x": {"shape": [None, 3]}}, {"u": {"shape": [1]}}, {}, "読めません"),
    ({"x": {"shape": [0]}}, {"u": {"shape": [1]}}, {}, "読めません"),
    ({"x": {"shape": [True]}}, {"u": {"shape": [1]}}, {}, "読めません"),
    ({"x": {"shape": 3}}, {"u": {"shape": [1]}}, {}, "読めません"),
    ({"x": {"shape": [1], "kind": "text"}}, {"u": {"shape": [1]}}, {},
     "使えるのは"),
    ({"x": {"shape": [1], "kind": ["wave"]}}, {"u": {"shape": [1]}}, {},
     "使えるのは"),
    ({"x": {"shape": [8], "kind": "image"}}, {"u": {"shape": [1]}}, {},
     "「チャンネル、高さ、幅」で書いてください。1 チャンネルなら「高さ、幅」"),
    ({"x": {"shape": [8], "kind": "points"}}, {"u": {"shape": [1]}}, {},
     "「点の数、1 点が持つ値の数」で書いてください。$"),
    ({"x": {"shape": [1]}}, {"u": {"shape": [1], "kind": "coordinate"}}, {},
     "vector にしてください"),
    ({"x": {"shape": [1]}}, {"u": {"shape": [1]}}, {"width": 0}, "width"),
    ({"x": {"shape": [1]}}, {"u": {"shape": [1]}}, {"depth": 1.5}, "depth"),
])
def test_unreadable_shapes(
    inputs: dict, outputs: dict, options: dict, message: str
) -> None:
    """
    読めない名前, 形, 種類を, 直し方の分かる文で断ることを確かめる関数

    Parameters
    ----------
    inputs: dict
        受け取るもの
    outputs: dict
        出すもの
    options: dict
        width か depth
    message: str
        エラーの文に入る言葉

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=message) as error:
        default_spec(inputs, outputs, **options)
    assert_screen_sentence(str(error.value))


@pytest.mark.parametrize("hide_torch", [False, True])
def test_without_torch(hide_torch: bool) -> None:
    """
    定義を書くだけなら PyTorch を読み込まず, PyTorch が無い環境でも書ける
    ことを確かめる関数

    Parameters
    ----------
    hide_torch: bool
        真なら, torch を読めない環境にしてから書く

    Returns
    ----------
    None
    """
    # sys.modules に None を置くと, その名前の import は ImportError になる
    hide = "sys.modules['torch'] = None; " if hide_torch else ""
    code = (
        f"import sys; {hide}"
        "from ml_modelcontrol import KIND_NAMES, default_spec, dump_spec; "
        "text = dump_spec(default_spec("
        "{'x': {'shape': [3, 32, 32]}}, {'y': {'shape': [1, 32, 32]}})); "
        "print(len(KIND_NAMES), sys.modules.get('torch') is not None, "
        "'nn.Conv2d' in text)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == [str(len(KIND_NAMES)), "False", "True"]
