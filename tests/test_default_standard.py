# 自動で書くモデルの入口で, 受け取る値の平均と幅をそろえ, 出口で, 答えを元の単位に
# 戻すこと
from typing import Optional
import warnings

import pytest
import torch
import yaml
from torch import nn

from ml_modelcontrol import (
    build_model, default_spec, dump_spec, export_python, get_unit, load_spec,
    ops, validate
)
from ml_modelcontrol.places import is_placewise
from test_defaults import INPUTS, OUTPUTS
from test_screen_text import assert_screen_sentence

# 受け取るものごとの, 平均と幅の形 (画像, 波形, 格子はチャンネルごと, ほかは最後
# の軸の列ごと. 1 つだけなら 1 つの数)
SHAPES = {
    "numbers": (5,), "single": (), "image": (3, 1, 1), "wave": (2, 1),
    "series": (4,), "plane": (2, 1, 1), "volume": (), "points": (3,)
}


def without(spec: dict) -> dict:
    """
    値をそろえる部品と, 元の単位に戻す部品を外した定義を返す関数

    Parameters
    ----------
    spec: dict
        自動で書いた定義

    Returns
    ----------
    plain: dict
        外した定義
    """
    nodes = {**spec["nodes"]}
    names = {name: nodes.pop(name)["inputs"] for name in [*nodes]
             if nodes[name]["unit"] == "op.Standardize"}

    def back(source: object) -> object:
        """
        入力元を, 外した部品の手前に戻す関数

        Parameters
        ----------
        source: object
            入力元

        Returns
        ----------
        source: object
            戻した入力元
        """
        if isinstance(source, dict):
            return {key: back(item) for key, item in source.items()}
        if isinstance(source, list):
            return [back(item) for item in source]

        return names.get(source, source)

    plain = {**spec, "outputs": back(spec["outputs"]), "nodes": {
        name: {**node, "inputs": back(node["inputs"])}
        for name, node in nodes.items()
    }}

    return plain


@pytest.mark.parametrize("extra", [{}, {"periodic": True}, {"near": 1}])
@pytest.mark.parametrize("name", INPUTS)
def test_nothing_changes_until_filled(name: str, extra: dict) -> None:
    """
    平均と幅を入れなければ, 部品の無いモデルと, 重みも, 出す値も, 勾配も 1 つも
    変わらない
    """
    item = {**INPUTS[name], **extra}
    made = {**OUTPUTS, "y": {"shape": [2]}}
    if extra:
        if name not in ("image", "wave", "plane"):
            return
        item["shape"] = [item["shape"][0], *[8] * len(item["shape"][1:])]
        made = {"y": {**item, **{key: None for key in extra}}}
        made["y"] = {"shape": item["shape"], "kind": item.get("kind") or {
            2: "wave", 3: "image"
        }[len(item["shape"])]}
    spec = default_spec({"x": item, "other": item}, made)
    units = [node.get("params", {}).get("inverse", False)
             for node in spec["nodes"].values()
             if node["unit"] == "op.Standardize"]
    assert units == [False] * 2 + [True] * len(made)
    assert validate(spec) == []

    value = torch.randn(3, *item["shape"]) * 200 + 300
    found = []
    for each in (spec, without(spec)):
        model = build_model(each, seed=0)
        given = value.clone().requires_grad_()
        output = model(x=given, other=value)
        output = output if isinstance(output, dict) else {"y": output}
        sum(item.square().sum() for item in output.values()).backward()
        found.append([given.grad, *output.values(),
                      *(weight.grad for weight in model.parameters())])
    assert all(torch.equal(*pair) for pair in zip(*found, strict=True))


@pytest.mark.parametrize("name", SHAPES)
def test_filled_model_is_the_model_of_even_values(name: str) -> None:
    """
    平均と幅を入れたモデルは, 先にそろえた値を, 部品の無いモデルに渡したときと同
    じ値を出す. 平均と幅は, 列かチャンネルごとに持つ
    """
    spec = default_spec({"x": INPUTS[name]}, {"y": {"shape": [2]}})
    model = build_model(spec, seed=0)
    unit = model.nodes["x_standard"]
    assert unit.mean.shape == unit.scale.shape == SHAPES[name]
    mean = 300 + 10 * torch.rand(unit.mean.numel())
    scale = 5 + torch.rand(unit.mean.numel())
    unit.fill(mean, scale)
    even = torch.randn(4, *INPUTS[name]["shape"])
    plain = build_model(without(spec), seed=0)
    value = even * unit.scale + unit.mean
    assert torch.allclose(model(value), plain(even), atol=1e-4)
    assert unit.settled

    # 定義と重みを保存して読み直しても, 書き出したコードでも, 同じ値
    saved = model.state_dict()
    again = build_model(load_spec(yaml.safe_load(dump_spec(spec))))
    space: dict = {}
    exec(export_python(spec), space)
    code = space["Model"]()
    for other in (again, code):
        other.load_state_dict(saved)
        assert torch.equal(other(value), model(value))


# 出すものごとの, 平均と幅の数
ANSWER_SIZES = {
    "values": 4, "value": 1, "same_image": 1, "small_image": 2,
    "large_image": 1, "long_wave": 1, "same_series": 2, "volume_out": 2,
    "same_points": 2, "new_points": 3
}


@pytest.mark.parametrize("name", OUTPUTS)
def test_filled_answer_is_in_its_own_unit(name: str) -> None:
    """
    出口の平均と幅を入れたモデルは, 部品の無いモデルが出す値に, 列かチャンネルごと
    に, 幅を掛けて平均を足した値を出す. 保存しても, 書き出したコードでも同じ値
    """
    spec = default_spec({"x": {"shape": [5]}}, {"y": OUTPUTS[name]})
    model = build_model(spec, seed=0)
    unit = model.nodes["y_unstandard"]
    size = ANSWER_SIZES[name]
    assert unit.mean.numel() == size
    unit.fill(300 + 10 * torch.rand(size), 5 + torch.rand(size))
    value = torch.randn(4, 5)
    plain = build_model(without(spec), seed=0)(value)
    assert torch.equal(model(value), plain * unit.scale + unit.mean)

    space: dict = {}
    exec(export_python(spec), space)
    code = space["Model"]()
    code.load_state_dict(model.state_dict())
    assert torch.equal(code(value), model(value))


def test_answers_with_a_range_are_not_touched() -> None:
    """
    範囲を書いた出すものには, 出口の部品を置かない (範囲に広げる部品がある)
    """
    spec = default_spec({"x": {"shape": [2]}}, {
        "y": {"shape": [1], "low": 0, "high": 500}, "z": {"shape": [1]}
    })
    assert "y_unstandard" not in spec["nodes"]
    assert spec["outputs"] == {"y": "y_range", "z": "z_unstandard"}


def test_places_with_a_range_are_not_touched() -> None:
    """
    範囲か, 上下する回数を書いた座標には置かない. 一緒に渡すほかの値には置く
    """
    for item in ({"low": 0, "high": 100}, {"cycles": 5}):
        spec = default_spec(
            {"x": {"shape": [1], "kind": "coordinate", **item},
             "t": {"shape": [2]}}, {"y": {"shape": [1]}}
        )
        assert [name for name, node in spec["nodes"].items()
                if node["unit"] == "op.Standardize"] == ["t_standard",
                                                         "y_unstandard"]


def test_grid_of_another_size_can_be_given() -> None:
    """
    平均と幅はチャンネルごとに持つので, 学習と違う大きさの格子も受け取れる
    """
    item = {"shape": [2, 8, 8], "kind": "grid", "near": 1}
    model = build_model(default_spec({"x": item}, {
        "y": {"shape": [1, 8, 8], "kind": "grid"}
    }))
    model.nodes["x_standard"].fill(torch.tensor([300.0, 0.0]),
                                   torch.tensor([10.0, 1.0]))
    assert model(torch.randn(3, 2, 20, 13)).shape == (3, 1, 20, 13)


def test_second_derivative_goes_through() -> None:
    """
    入口の部品を通しても, 受け取る値での 2 階の微分は, 初めは部品の無いときと同
    じ. 平均と幅を入れると, 元の単位での微分になる
    """
    spec = default_spec({"x": {"shape": [2]}}, {"u": {"shape": []}})
    models = [build_model(each, seed=0).double()
              for each in (spec, without(spec))]

    def curve(model: nn.Module, value: torch.Tensor) -> torch.Tensor:
        """
        出す値を, 受け取る値で 2 回微分する関数

        Parameters
        ----------
        model: nn.Module
            モデル
        value: torch.Tensor
            受け取る値

        Returns
        ----------
        second: torch.Tensor
            2 階の微分の, 対角の和
        """
        value = value.clone().requires_grad_()
        first, = torch.autograd.grad(model(value).sum(), value,
                                     create_graph=True)
        second = sum(torch.autograd.grad(
            first[:, axis].sum(), value, retain_graph=True
        )[0][:, axis] for axis in range(2))

        return second

    even = torch.randn(5, 2, dtype=torch.float64)
    plain = curve(models[1], even)
    assert plain.abs().min() > 0
    assert torch.equal(curve(models[0], even), plain)
    models[0].nodes["x_standard"].fill(torch.zeros(2), torch.full((2,), 4.0))
    assert torch.allclose(curve(models[0], 4 * even), plain / 16)


def test_complex_values_keep_their_direction() -> None:
    """
    複素数は, 大きさだけをそろえ, 向きを変えない
    """
    spec = default_spec(
        {"x": {"shape": [1, 16], "kind": "wave", "complex": True}},
        {"y": {"shape": [2]}}
    )
    unit = build_model(spec).nodes["x_standard"]
    unit.fill(torch.tensor(0.0), torch.tensor(50.0))
    value = 50 * torch.randn(3, 1, 16, dtype=torch.complex64)
    found = unit(value)
    assert torch.allclose(found.angle(), value.angle(), atol=1e-5)
    assert torch.allclose(found.abs(), value.abs() / 50)


def test_weights_without_the_values_are_used_as_they_are() -> None:
    """
    部品の無いモデルの重みを読むと, そろえずに使うことを伝え, 今までと同じ値を出
    す. 平均と幅のある重みでは, 何も伝えない
    """
    spec = default_spec({"x": {"shape": [3]}}, {"y": {"shape": [2]}})
    old = build_model(without(spec), seed=0)
    model = build_model(spec, seed=1)
    model.nodes["x_standard"].fill(torch.full((3,), 9.0), torch.ones(3) * 2)
    with pytest.warns(UserWarning, match="x_standard、y_unstandard の平") as told:
        model.load_state_dict(old.state_dict())
    assert len(told) == 1
    assert_screen_sentence(str(told[0].message))
    value = torch.randn(4, 3)
    assert torch.equal(model(value), old(value))
    assert model.nodes["x_standard"].settled
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.load_state_dict(model.state_dict())

    # 2 つのモデルの片方の重みだけを読むと, もう片方の平均と幅は変わらない
    pair = nn.ModuleDict({"first": build_model(spec), "second": model})
    model.nodes["x_standard"].fill(torch.full((3,), 9.0), torch.ones(3) * 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pair.load_state_dict({
            f"first.{name}": item
            for name, item in pair["first"].state_dict().items()
        }, strict=False)
    assert model.nodes["x_standard"].mean.tolist() == [9.0] * 3
    fresh = nn.ModuleDict({"first": build_model(spec),
                           "second": build_model(spec)})
    fresh.load_state_dict(pair["first"].state_dict(prefix="first."),
                          strict=False)
    assert [item.nodes["x_standard"].settled
            for item in fresh.values()] == [True, False]

    # 片方だけが無い重みは, 壊れているとみなして断る
    broken = model.state_dict()
    broken.pop("nodes.x_standard.scale")
    with pytest.raises(RuntimeError, match="scale"):
        model.load_state_dict(broken)


def test_unit_refuses_what_it_cannot_use() -> None:
    """
    0 以下の幅, 有限でない値, 数の合わない列を, 分かる文で断る
    """
    unit = ops.Standardize(2)
    for mean, scale in (([0.0, 0.0], [1.0, 0.0]), ([0.0, 0.0], [1.0, -1.0]),
                        ([float("nan"), 0.0], [1.0, 1.0]),
                        ([0.0, 0.0], [1.0, float("inf")])):
        with pytest.raises(ValueError, match="有限の数") as error:
            unit.fill(torch.tensor(mean), torch.tensor(scale))
        assert_screen_sentence(str(error.value))
    assert unit.mean.tolist() == [0, 0] and unit.scale.tolist() == [1, 1]
    assert not unit.settled
    for value in (torch.zeros(4, 1), torch.zeros(4, 3), torch.tensor(1.0)):
        with pytest.raises(ValueError, match="列かチャンネルの数") as error:
            unit(value)
        assert_screen_sentence(str(error.value))

    # 部品の一覧の説明
    listed = get_unit("op.Standardize")
    assert listed.description
    assert all(param.description for param in listed.params)


def test_half_precision_stays_half() -> None:
    """
    入口では, 半精度の値を半精度のまま返す. 整数は小数にする
    """
    unit = ops.Standardize(2)
    unit.fill(torch.tensor([300.0, 1.0]), torch.tensor([3.0, 1.0]))
    assert unit(torch.ones(4, 2, dtype=torch.float16)).dtype == torch.float16
    assert unit(torch.ones(4, 2, dtype=torch.float64)).dtype == torch.float64
    assert unit(torch.ones(4, 2, dtype=torch.long)).dtype == torch.float32
    back = ops.Standardize(2, inverse=True)
    back.fill(torch.tensor([300.0, 1.0]), torch.tensor([3.0, 1.0]))
    value = torch.randn(4, 2, dtype=torch.float64)
    assert torch.allclose(back(unit(value)), value, atol=1e-5)


@pytest.mark.parametrize("size", [None, 2])
@pytest.mark.parametrize("half", [torch.float16, torch.bfloat16])
def test_answers_are_not_rounded_to_half(
    size: Optional[int], half: torch.dtype
) -> None:
    """
    層が半精度で計算しても, 元の単位に戻した答えは単精度で返し, 近い値を同じ値に
    丸めない. 重みごと半精度にしたモデルは, 半精度のまま返す
    """
    unit = ops.Standardize(size, inverse=True)
    count = size or 1
    unit.fill(torch.full((count,), 302.8), torch.full((count,), 2.3))
    value = torch.tensor([0.1, 0.11, 0.12, 0.13]).to(half)
    value = value[:, None].expand(4, count)
    answer = unit(value)
    assert answer.dtype == torch.float32
    assert torch.allclose(answer, 302.8 + 2.3 * value.float(), atol=1e-4)
    assert len(answer[:, 0].to(half).unique()) == 1
    assert len(answer[:, 0].unique()) == 4
    assert unit(value.double()).dtype == torch.float64
    assert unit.to(half)(value).dtype == half


def test_answers_learned_in_half_precision_are_not_rounded() -> None:
    """
    半精度で学ぶ設定 (autocast) でも, 自動で書いたモデルの答えは単精度になる
    """
    model = build_model(default_spec({"x": {"shape": [3]}},
                                     {"y": {"shape": [1]}}), seed=0)
    model.nodes["y_unstandard"].fill(torch.tensor([302.8]),
                                     torch.tensor([2.3]))
    value = torch.randn(32, 3, generator=torch.Generator().manual_seed(0))
    with torch.autocast("cpu", torch.bfloat16), torch.no_grad():
        answer = model(value)
    assert answer.dtype == torch.float32
    assert len(answer.unique()) > len(answer.bfloat16().unique())


def test_only_columns_are_calculated_by_place() -> None:
    """
    列ごとにそろえる部品だけを, 場所を小分けにして計算できるとみなす
    """
    assert is_placewise(ops.Standardize(3), 2)
    assert is_placewise(ops.Standardize(), 3)
    assert not is_placewise(ops.Standardize(3, 2), 4)
