# 場所の多い計算を小分けにするのが, 答えの変わらないモデルだけのこと
from typing import Any, Callable, Optional

import pytest
import torch
from torch import nn

from ml_modelcontrol import build_model, load_spec, ops, places
from ml_modelcontrol.formula.model import FormulaModel
from ml_modelcontrol.model import GraphModel
from ml_modelcontrol.places import (
    ALONG_DIM, ELEMENTWISE, LAST_AXIS, in_portions, is_placewise
)

# 部品を作るのに要る引数 (書いていない部品は, 引数なしで作れる)
ARGS: dict = {
    nn.Linear: (5, 3), nn.Threshold: (0.1, 0.0), ops.Rescale: (0.0, 2.0),
    ops.ToRange: ([0.0] * 5, [1.0, 2.0, 3.0, 4.0, 5.0]), ops.Concat: (-1,),
    nn.Softmax: (-1,), nn.LogSoftmax: (-1,), nn.Softmin: (-1,)
}


class OwnTanh(nn.Tanh):
    # 自分で書いた部品 (計算は nn.Tanh と同じだが, 中身を見ていないので分けない)
    pass


def network(*units: tuple, width: int = 6) -> GraphModel:
    """
    部品を 1 列につないだモデルを作る関数

    Parameters
    ----------
    *units: tuple
        部品の名前と引数
    width: int = 6
        入力の最後の軸の大きさ

    Returns
    ----------
    model: GraphModel
        評価の形のモデル
    """
    nodes, source = {}, "x"
    for number, (unit, params) in enumerate(units):
        name = f"part{number}"
        nodes[name] = {"unit": unit, "params": params, "inputs": source}
        source = name
    model = build_model(load_spec({
        "format_version": 1, "name": "line",
        "inputs": {"x": {"shape": [2, width]}}, "nodes": nodes,
        "outputs": {"y": source}
    }), seed=0).eval()

    return model


def linear(inside: int, outside: int) -> tuple:
    """
    nn.Linear の名前と引数を返す関数

    Parameters
    ----------
    inside: int
        受け取る幅
    outside: int
        出す幅

    Returns
    ----------
    unit: tuple
        部品の名前と引数
    """
    unit = ("nn.Linear", {"in_features": inside, "out_features": outside})

    return unit


def counted(
    model: nn.Module, *inputs: torch.Tensor
) -> tuple[Any, list[tuple[int, ...]]]:
    """
    小分けの計算をして, 出力と, 1 回ごとに渡した値の形を返す関数

    Parameters
    ----------
    model: nn.Module
        モデル
    *inputs: torch.Tensor
        渡す値

    Returns
    ----------
    result: tuple[Any, list[tuple[int, ...]]]
        出力と, 渡した値の形
    """
    shapes: list = []

    def call(parts: Any) -> Any:
        shapes.append(tuple(parts[0].shape))
        return model(*parts)

    with torch.no_grad():
        value = in_portions(model, call, inputs)

    return value, shapes


@pytest.fixture(autouse=True)
def small(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    幅 8 の層なら 1 回に 10 か所になるように, 小分けの大きさを下げる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        値の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(places, "LAYER_BYTES", 10 * 8 * 4)


@pytest.mark.parametrize("lead, sizes", [
    ((35,), [(10, 6)] * 3 + [(5, 6)]),
    ((2, 5, 3), [(1, 1, 10, 6)] * 3),
    ((5, 2), [(5, 2, 6)])
])
def test_many_places_are_split(lead: tuple, sizes: list) -> None:
    """
    場所が多いときだけ小分けにし, 答えも形も, 分けないときと同じことを確かめる
    関数

    Parameters
    ----------
    lead: tuple
        場所の並び
    sizes: list
        1 回ごとに渡す値の形

    Returns
    ----------
    None
    """
    model = network(linear(6, 8), ("nn.GELU", {}), linear(8, 3))
    x = torch.randn(*lead, 6)
    value, shapes = counted(model, x)
    assert shapes == sizes
    with torch.no_grad():
        assert torch.allclose(value, model(x), atol=1e-6)
    assert value.shape == (*lead, 3)


def test_two_inputs_and_outputs() -> None:
    """
    2 つの値を渡して 2 つの出力を返すモデルも, 同じ場所どうしを一緒に渡すことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = build_model(load_spec({
        "format_version": 1, "name": "two",
        "inputs": {"x": {"shape": [2, 3]}, "t": {"shape": [2, 1]}},
        "nodes": {
            "both": {"unit": "op.Concat", "params": {"dim": -1},
                     "inputs": {"xs": ["x", "t"]}},
            "wide": {"unit": "nn.Linear", "inputs": "both",
                     "params": {"in_features": 4, "out_features": 8}},
            "share": {"unit": "nn.Softmax", "params": {"dim": -1},
                      "inputs": "wide"}
        },
        "outputs": {"y": "share", "raw": "both"}
    }), seed=0).eval()
    x, t = torch.randn(4, 6, 3), torch.randn(4, 6, 1)
    value, shapes = counted(model, x, t)
    assert shapes == [(1, 10, 3), (1, 10, 3), (1, 4, 3)]
    with torch.no_grad():
        whole = model(x, t)
    assert value.keys() == whole.keys()
    assert all(torch.allclose(value[key], whole[key], atol=1e-6)
               for key in whole)

    # 並びの違う値は, 件ごとの値を全ての場所に広げて使うかもしれないので分けない
    with torch.no_grad():
        assert places.portion_size(model, [x, t]) == 10
        assert places.portion_size(model, [x, t[:, :1]]) == 0


@pytest.mark.parametrize(
    "kind", [*ELEMENTWISE, *LAST_AXIS, *ALONG_DIM, nn.LayerNorm, nn.PReLU],
    ids=lambda kind: kind.__name__
)
def test_listed_units_are_placewise(kind: type) -> None:
    """
    一覧に入れた全ての部品が, 本当に 1 か所ごとに計算することを確かめる関数

    Parameters
    ----------
    kind: type
        部品の種類

    Returns
    ----------
    None
    """
    size = 6 if kind is nn.GLU else 5
    args = (size,) if kind is nn.LayerNorm else ARGS.get(kind, ())
    unit = kind(*args).eval()
    assert is_placewise(unit, 4)
    count = 2 if kind in (ops.Add, ops.Multiply, ops.Concat) else 1
    inputs = [torch.randn(2, 3, 4, size) for _ in range(count)]
    with torch.no_grad():
        whole = unit(*inputs)
        alone = torch.stack([
            unit(*(item.flatten(0, 2)[row][None, None, None]
                   for item in inputs))[0, 0, 0] for row in range(24)
        ])
    assert whole.shape[:-1] == (2, 3, 4)
    assert torch.allclose(whole.flatten(0, 2), alone, atol=1e-6)


@pytest.mark.parametrize("unit", [
    nn.Softmax(dim=1), nn.Softmax(), nn.LayerNorm([4, 5]), nn.PReLU(3),
    ops.Concat(), ops.L2Normalize(dim=1), nn.GLU(dim=1), nn.Flatten(),
    nn.Flatten(0, 1), nn.BatchNorm1d(5), nn.InstanceNorm1d(5),
    nn.GroupNorm(1, 5), nn.Conv1d(3, 3, 1), nn.RReLU(), nn.AlphaDropout(),
    nn.LSTM(5, 5), nn.MultiheadAttention(5, 1), ops.Mean(), ops.CumSum(),
    ops.Reshape([-1]), ops.Positions(), ops.Reparameterize(), OwnTanh(),
    nn.Sequential(nn.Tanh())
], ids=lambda unit: str(unit).split("\n")[0])
def test_other_units_are_not_placewise(unit: nn.Module) -> None:
    """
    場所どうしで計算する部品, 乱数を引く部品, 軸を最後だと決められない部品, 自分
    で書いた部品は, 分けないことを確かめる関数

    Parameters
    ----------
    unit: nn.Module
        部品

    Returns
    ----------
    None
    """
    assert not is_placewise(unit.eval(), 4)


def test_axis_is_read_from_the_value() -> None:
    """
    dim=1 が最後の軸になるかを, 渡した値の軸の数で決めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    model = network(linear(6, 8), ("nn.Softmax", {"dim": 1}))
    flat, square = torch.randn(30, 6), torch.randn(3, 10, 6)
    assert len(counted(model, flat)[1]) == 3
    value, shapes = counted(model, square)
    assert shapes == [(3, 10, 6)]
    assert torch.allclose(value.sum(1), torch.ones(3, 8))


@pytest.mark.parametrize("change", [
    lambda model: model.train(),
    lambda model: model.nodes["part1"].register_forward_hook(
        lambda *found: None
    ),
    lambda model: model.nodes["part0"].register_forward_pre_hook(
        lambda *found: None
    ),
    lambda model: model.nodes.update({"part1": OwnTanh().eval()})
], ids=["学習の形", "途中の値を読む hook", "入力を読む hook", "自作の部品"])
def test_whole_when_unsure(
    change: Callable[[GraphModel], Optional[object]]
) -> None:
    """
    乱数を引く学習の形, 途中の値を読む所があるモデル, 自分で書いた部品のあるモデ
    ルは, 分けずに計算することを確かめる関数

    Parameters
    ----------
    change: Callable[[GraphModel], Optional[object]]
        モデルを変える関数

    Returns
    ----------
    None
    """
    model = network(linear(6, 8), ("nn.Dropout", {"p": 0.5}), linear(8, 3))
    x = torch.randn(30, 6)
    assert len(counted(model, x)[1]) == 3
    change(model)
    assert counted(model, x)[1] == [(30, 6)]


def test_formula_is_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    式でつないだモデルの計算でも分け, 勾配を求めるときは分けないことを確かめる
    関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        数えるための差し替え

    Returns
    ----------
    None
    """
    inner = network(linear(6, 8), ("nn.GELU", {}), linear(8, 3))
    spec = {
        "format_version": 4, "name": "色", "formula": "mean(場, dim=2)",
        "inputs": {"x": {"shape": [2, 5, 3, 6]}},
        "models": {"F": {"spec": inner.spec}}, "values": {"場": "F(x)"},
        "outputs": {"value": {"shape": [2, 5, 3]}}
    }
    model = FormulaModel(spec, {"F": inner}).eval()
    calls: list = []
    original = GraphModel.forward

    def forward(self: GraphModel, *args: Any, **kwargs: Any) -> Any:
        calls.append(None)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(GraphModel, "forward", forward)
    x = torch.randn(2, 5, 3, 6)
    with torch.no_grad():
        value = model(x)
    assert len(calls) == 3
    calls.clear()
    learned = model(x)
    assert len(calls) == 1 and learned.requires_grad
    assert torch.allclose(value, learned, atol=1e-6)
