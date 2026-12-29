"""
1 チャンネルの画像, 波形, 格子と 1 列の時系列を, チャンネルか列の軸を省いて書いた
ときに, 省かずに書いたときと同じモデルになることのテスト
"""

import copy
import itertools
from typing import Any, Union

import pytest
import torch

from ml_modelcontrol import (
    build_model, default_spec, export_python, validate
)

# 種類ごとの, 軸を省いた 1 件の形
PLAIN = {"image": [28, 20], "wave": [50], "series": [30], "grid": [12]}


def with_axis(kind: str, count: int = 1) -> list[int]:
    """
    チャンネルか列の軸を省かない 1 件の形を返す関数

    Parameters
    ----------
    kind: str
        種類
    count: int = 1
        チャンネルか列の数

    Returns
    ----------
    shape: list[int]
        1 件の形
    """
    shape = [*PLAIN[kind], count] if kind == "series" else (
        [count, *PLAIN[kind]]
    )

    return shape


def renamed(source: Any, old: str, new: str) -> Any:
    """
    ノードの入力元の名前を 1 つ替える関数

    Parameters
    ----------
    source: Any
        入力元
    old: str
        替える名前
    new: str
        替えた後の名前

    Returns
    ----------
    changed: Any
        替えた入力元
    """
    if isinstance(source, dict):
        changed: Any = {key: renamed(item, old, new)
                        for key, item in source.items()}
    elif isinstance(source, list):
        changed = [renamed(item, old, new) for item in source]
    else:
        changed = new if source == old else source

    return changed


@pytest.mark.parametrize("mark", [{}, {"complex": True}])
@pytest.mark.parametrize("kind", PLAIN)
def test_axis_can_be_left_out(kind: str, mark: dict) -> None:
    """
    軸を省いた形, 1 チャンネル, 3 チャンネルのどの組でも, 書いた形の値を受け取り,
    書いた形の値を出す
    """
    shapes = [PLAIN[kind], with_axis(kind), with_axis(kind, 3)]
    dtype = torch.complex64 if mark else torch.float32
    for given, made in itertools.product(shapes, repeat=2):
        spec = default_spec({"x": {"shape": given, "kind": kind, **mark}},
                            {"y": {"shape": made, "kind": kind, **mark}})
        validate(copy.deepcopy(spec))
        output = build_model(spec)(torch.randn(2, *given, dtype=dtype))
        assert output.shape == (2, *made) and output.dtype == dtype


@pytest.mark.parametrize("extra", [{}, {"periodic": True}, {"near": 1}])
@pytest.mark.parametrize("kind", PLAIN)
def test_inside_is_the_same(kind: str, extra: dict) -> None:
    """
    入口で軸を足し, 出口で外すほかは, 軸を省かずに書いたモデルと同じ層になる
    """
    if extra and kind == "series":
        extra = {}
    item = {"kind": kind, **extra}
    full = default_spec({"x": {"shape": with_axis(kind), **item}},
                        {"y": {"shape": with_axis(kind), "kind": kind}})
    short = default_spec({"x": {"shape": PLAIN[kind], **item}},
                         {"y": {"shape": PLAIN[kind], "kind": kind}})
    nodes = dict(short["nodes"])
    first, last = nodes.pop("x_channel"), nodes.pop("y_flat")
    assert (first["unit"], last["unit"]) == ("nn.Unflatten", "nn.Flatten")
    assert first["inputs"] == "x_standard"
    assert {
        name: {**node, "inputs": renamed(node["inputs"], "x_channel",
                                         "x_standard")}
        for name, node in nodes.items()
    } == full["nodes"]
    assert last["inputs"] == full["outputs"]["y"]

    # 段の中の残差の畳み込みも, 軸を書いたときと同じように入る
    assert any(name.endswith("_refine2") for name in nodes) is not bool(extra)

    # 重みが同じなら, 出す値も同じ
    torch.manual_seed(0)
    one = build_model(full)
    torch.manual_seed(0)
    other = build_model(short)
    values = torch.randn(2, *PLAIN[kind])
    axis = -1 if kind == "series" else 1
    assert torch.equal(other(values),
                       one(values.unsqueeze(axis)).squeeze(axis))

    # 近くだけを見る規則は, バッチの軸の無い 1 件だけの値も, 軸を書いたときと同
    # じように受け取る
    if "near" in extra:
        assert torch.equal(other(values[0]), one(values[:1, None][0])[0])


@pytest.mark.parametrize("kind", PLAIN)
def test_numbers_reach_the_same_levels(kind: str) -> None:
    """
    一緒に受け取った数は, 軸を省いても, 省かずに書いたときと同じ段に届く
    """
    told = []
    for shape in (with_axis(kind), PLAIN[kind]):
        item = {"shape": shape, "kind": kind}
        nodes = default_spec({"x": item, "t": {"shape": [2]}},
                             {"y": item})["nodes"]
        told.append([name for name in nodes if name.endswith("_told_add")])
    assert told[0] == told[1] and told[0]


@pytest.mark.parametrize(("output", "shape"), [
    # 種類を省いた出すものは, 同じ形なら同じ種類
    ({"shape": [28, 28]}, (28, 28)),
    ({"shape": [10]}, (10,)),
    ({"shape": []}, ()),
    ({"shape": [28, 28], "kind": "image", "low": 0, "high": 1}, (28, 28))
])
def test_other_outputs_of_a_plain_image(
    output: dict[str, Union[str, int, list]], shape: tuple[int, ...]
) -> None:
    """
    軸を省いた画像と数を一緒に受け取り, 画像も数も出せる. コードにも書き出せる
    """
    spec = default_spec({
        "x": {"shape": [28, 28], "kind": "image"}, "t": {"shape": [1]}
    }, {"y": output})
    assert ("y_flat" in spec["nodes"]) is (shape == (28, 28))
    assert "x (画像 28 × 28)" in spec["description"]
    model = build_model(spec)
    made = model(torch.randn(2, 28, 28), torch.randn(2, 1)).detach()
    assert made.shape == (2, *shape) and export_python(spec)
    if "low" in output:
        assert 0 <= float(made.min()) and float(made.max()) <= 1


def test_names_do_not_clash() -> None:
    """
    足すノードの名前が, 使う人の付けた名前と重ならない
    """
    spec = default_spec({
        "x": {"shape": [16], "kind": "wave"},
        "x_channel": {"shape": [16], "kind": "wave"}
    }, {"y": {"shape": [16]}})
    values = torch.randn(2, 16)
    assert build_model(spec)(values, values).shape == (2, 16)
